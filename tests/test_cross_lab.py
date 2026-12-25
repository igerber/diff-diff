"""Tests for tools/reviewer-eval/cross_lab: the sandbox, the clones, the prompt and the records."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
if not os.path.isdir(os.path.join(TOOLS, "reviewer-eval", "cross_lab")):
    pytest.skip("cross-lab harness not present (isolated install)", allow_module_level=True)
if sys.platform == "win32":
    pytest.skip("the harness is for macOS", allow_module_level=True)
sys.path[:0] = [os.path.join(TOOLS, "reviewer-eval"), TOOLS]

import run_cross_lab as cli  # noqa: E402
from adapters.corpus_loader import CorpusLoader  # noqa: E402
from cross_lab import (  # noqa: E402
    clone,
    contain,
    estimate,
    identity,
    logins,
    preflight,
    prompt,
    reviewer,
    runners,
    toolbox,
    usage,
)
from eval_core.models import RunResult  # noqa: E402
from eval_core.runner import run_matrix  # noqa: E402
from eval_core.store import RunStore, run_key  # noqa: E402

on_macos = pytest.mark.skipif(sys.platform != "darwin", reason="needs the macOS sandbox")
ARMS = {a["id"]: a for a in identity.arms()}
TOKEN = "secret-login-value-0123456789"


@pytest.fixture
def root(tmp_path, monkeypatch):
    """The harness folders in a temporary place, with a stand-in for every program."""
    monkeypatch.setattr(contain, "ROOT", os.path.realpath(tmp_path) + "/ddr")
    contain.folder("tools")
    monkeypatch.setattr(toolbox, "checked", lambda mode: {"version": "1", "sha256": mode})
    monkeypatch.setattr(logins, "place", lambda mode, base: ({"LOGIN": TOKEN}, [TOKEN]))
    monkeypatch.setattr(logins, "after", lambda mode, base, values: [])
    return contain.ROOT


# --------------------------------------------------------------------------- #
# Containment
# --------------------------------------------------------------------------- #


def in_sandbox(base, proxy, script, allow=()):
    return subprocess.run(
        contain.contained(["/bin/sh", "-c", script], base, contain.folder("tools"), proxy.port, allow),
        env=contain.environment(base, contain.folder("tools"), proxy.port),
        cwd=os.path.join(base, "repo"), capture_output=True, text=True, timeout=60,
    )  # fmt: skip


@on_macos
def test_the_sandbox_limits_reads_writes_and_network(root, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    with contain.review_folder() as base, contain.Proxy(()) as proxy:
        assert in_sandbox(base, proxy, "echo x > ../out/f && cat ../out/f").stdout == "x\n"
        for script in (f"cat {outside}", f"echo x > {tmp_path}/new", "echo x > f"):
            done = in_sandbox(base, proxy, script)
            assert done.returncode and "Operation not permitted" in done.stderr
        with socket.create_server(("127.0.0.1", 0)) as server:
            curl = f"curl -sS -m 5 --noproxy '*' http://127.0.0.1:{server.getsockname()[1]}"
            assert in_sandbox(base, proxy, curl).returncode == 7  # could not connect
            assert in_sandbox(base, proxy, curl, allow=["listen"]).returncode == 7
        wait = "nc -l 127.0.0.1 0 & sleep 1; kill $! && echo waiting"
        assert "waiting" not in in_sandbox(base, proxy, wait).stdout
        assert "waiting" in in_sandbox(base, proxy, wait, allow=["listen"]).stdout
        done = in_sandbox(base, proxy, "curl -sS -m 5 https://github.com")
        assert "response 403" in done.stderr
        assert proxy.asked("github.com") == [False]
    assert os.listdir(contain.folder("live")) == []


def test_the_environment_inherits_nothing(root, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent")
    env = contain.environment("/b", "/t", 1)
    assert not {"OPENAI_API_KEY", "SSH_AUTH_SOCK", "GH_TOKEN"} & set(env)
    assert env["HOME"] == "/b/home" and env["https_proxy"] == "http://127.0.0.1:1"


def ask(port, request):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as one:
        one.sendall(request)
        return one.recv(4096)


@on_macos
def test_a_review_cannot_change_its_own_rules(root):
    with contain.review_folder() as base, contain.Proxy(()) as proxy:
        runners.Agy.setup(base)

        def inside(command, allow=()):
            argv = contain.contained(
                ["/bin/sh", "-c", command], base, contain.ROOT, proxy.port, allow
            )
            env = {"HOME": f"{base}/home", "TMPDIR": f"{base}/tmp"}
            return subprocess.run(argv, env=env, cwd=base, capture_output=True).returncode == 0

        settings = "echo >> $HOME/.gemini/antigravity-cli/settings.json"
        for command in ("echo >> $HOME/.gemini/config/hook.py", "rm $HOME/.gemini/config/hooks.json",
                        "mv $HOME/.gemini/config $TMPDIR/a", "mv $HOME/.gemini $TMPDIR/b",
                        "mv $HOME $TMPDIR/c", settings):  # fmt: skip
            assert not inside(command), command
        assert inside("echo x > $HOME/.gemini/antigravity-cli/session")
        assert inside("mkdir -p $HOME/.gemini/config/projects/a")
        assert inside(settings, ("settings",))  # for the sign-in only


def test_the_proxy_lets_listed_hosts_through_and_logs_all(monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as server:

        def answer():
            one, _ = server.accept()
            with one:
                one.sendall(b"hello " + one.recv(100))

        threading.Thread(target=answer, daemon=True).start()
        real = socket.create_connection
        place = server.getsockname()
        with contain.Proxy(["Good.example"]) as proxy:

            def connect(address, **kwargs):
                return real(place if address == ("good.example", 443) else address, **kwargs)

            monkeypatch.setattr(contain.socket, "create_connection", connect)
            with real(("127.0.0.1", proxy.port), timeout=5) as one:
                one.sendall(b"CONNECT good.example:443 HTTP/1.1\r\n\r\n")
                assert b"200" in one.recv(4096)
                one.sendall(b"you")
                assert one.recv(100) == b"hello you"
            monkeypatch.setattr(contain.socket, "create_connection", real)
            for request in (
                b"CONNECT bad.example:443 HTTP/1.1\r\n\r\n",
                b"CONNECT good.example.bad.example:443 HTTP/1.1\r\n\r\n",
                b"CONNECT good.example:22 HTTP/1.1\r\n\r\n",
                b"GET http://good.example/ HTTP/1.1\r\n\r\n",
            ):
                assert b"403" in ask(proxy.port, request)
            log = [(e["host"], e["port"], e["allowed"]) for e in proxy.log]
    assert log == [
        ("good.example", 443, True),
        ("bad.example", 443, False),
        ("good.example.bad.example", 443, False),
        ("good.example", 22, False),
        ("good.example", 80, False),
    ]


def test_only_plain_files_are_collected(tmp_path):
    base = tmp_path / "base"
    out = base / "out"
    out.mkdir(parents=True)
    (tmp_path / "secret").write_text("secret")
    (out / "plain").write_text("fine")
    (out / "link").symlink_to(tmp_path / "secret")
    (out / "folder").symlink_to(tmp_path)
    os.mkfifo(out / "pipe")
    os.link(tmp_path / "secret", out / "second-name")
    assert contain.collect(str(base), "out/plain") == "fine"
    assert contain.collect(str(base), "out/missing") is None
    for name in ("link", "folder/secret", "pipe", "second-name", "../out/plain"):
        with pytest.raises(contain.Refused):
            contain.collect(str(base), f"out/{name}")
    assert contain.names(str(base), "out/folder", "secret") in ([], ["out/folder/secret"])


def test_a_review_folder_is_deleted_however_it_ends(root):
    for error in (KeyboardInterrupt, RuntimeError):
        with pytest.raises(error):
            with contain.review_folder() as base:
                closed = os.path.join(base, "home", "closed")
                os.makedirs(os.path.join(closed, "x"))
                if hasattr(os, "chflags"):
                    os.chflags(os.path.join(closed, "x"), 0x2)  # locked, as in Finder
                os.chmod(closed, 0o000)
                raise error
        assert os.listdir(contain.folder("live")) == []
    os.makedirs(os.path.join(contain.folder("live"), "crashed", "home"))
    contain.remove_leftovers()
    assert os.listdir(contain.folder("live")) == []


def test_one_command_at_a_time(root):
    with contain.lock():
        with pytest.raises(contain.Refused, match="another command"):
            with contain.lock():
                pass


# --------------------------------------------------------------------------- #
# Clones and the prompt
# --------------------------------------------------------------------------- #

RATIONALE = "the weights are applied twice here so that every estimate comes out too small by half"


@pytest.fixture
def source(tmp_path):
    """A small repository with a folder of answer keys, and a corpus of two cases on it."""
    repo = tmp_path / "source"
    files = {
        "a.py": "".join(f"line {i}\n" for i in range(30)),
        "gone.py": "x = 1\n",
        ".gitignore": "*.log\n",
        "kept.log": "tracked although ignored\n",
        "tools/reviewer-eval/key.json": RATIONALE,
        "tools/reviewer-eval/cases/case-range/case.json": "{}",
        "tests/fixtures/codex_stderr_1.txt": "a saved review",
        "docs/methodology/REGISTRY.md": (
            "# Registry\n\n## Numerical conventions\nNC-CASE\n\n## SunAbraham\nSA-CASE\n"
        ),
    }
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    clone.git(str(repo), "init", "-q", "-b", "main")
    clone._commit(str(repo), "Old history that explains the bug")
    base = clone.git(str(repo), "rev-parse", "HEAD").strip()
    (repo / "a.py").write_text(files["a.py"].replace("line 15\n", "line 15 changed\n"))
    (repo / "gone.py").unlink()
    (repo / "new.py").write_text("y = 2\n")
    clone._commit(str(repo), "Fix")
    head = clone.git(str(repo), "rev-parse", "HEAD").strip()

    def case(name, fixture, **more):
        folder = tmp_path / "corpus" / "cases" / "s" / name
        folder.mkdir(parents=True)
        key = {"id": f"case-{name}", "stratum": "s", "fixture": {"base_sha": base, **fixture},
               "notes": RATIONALE, **more}  # fmt: skip
        (folder / "case.json").write_text(json.dumps(key))
        (folder / "change.diff").write_text(clone.git(str(repo), "diff", base, head))

    case("range", {"kind": "git_range", "head_sha": head})
    case("patch", {"kind": "stored_patch", "patch": "change.diff"})
    found = CorpusLoader(str(tmp_path / "corpus"), str(repo)).load_cases()
    return str(repo), {c.id: c for c in found}


def build(source, name, target, **kwargs):
    repo, cases = source
    target.mkdir()
    return clone.build(cases[name], str(target), source=repo, **kwargs)


def test_extra_files_do_not_follow_links_out_of_the_clone(source, tmp_path):
    repo, cases = source
    case = cases["case-patch"]
    outside = tmp_path / "outside" / "note.md"
    outside.parent.mkdir()
    outside.write_text("mine")
    clone.git(repo, "switch", "-q", "-c", "links", case.fixture["base_sha"])
    os.symlink(outside, os.path.join(repo, "CLAUDE.md"))
    os.symlink(outside.parent, os.path.join(repo, "folder"))
    clone._commit(repo, "Links")
    case.fixture["base_sha"] = clone.git(repo, "rev-parse", "HEAD").strip()
    made = build(source, case.id, tmp_path / "c", extra={"CLAUDE.md": "word"})
    with open(os.path.join(made.path, "CLAUDE.md")) as fh:
        assert fh.read() == "word"
    with pytest.raises(contain.Refused, match="behind a link"):
        build(source, case.id, tmp_path / "d", extra={"folder/note.md": "word"})
    assert outside.read_text() == "mine" and os.listdir(outside.parent) == ["note.md"]


def test_a_clone_holds_the_change_and_nothing_else(source, tmp_path):
    made = [build(source, f"case-{kind}", tmp_path / kind) for kind in ("range", "patch")]
    assert made[0].diff == made[1].diff
    assert made[0].names.splitlines() == ["M\ta.py", "D\tgone.py", "A\tnew.py"]
    # five lines of context, as in production
    assert "\n line 10\n" in made[0].diff and "\n line 9\n" not in made[0].diff
    path = made[0].path
    assert not os.path.exists(f"{path}/tools/reviewer-eval")
    assert not os.path.exists(f"{path}/tests/fixtures/codex_stderr_1.txt")
    assert os.path.exists(f"{path}/kept.log")
    assert clone.git(path, "log", "--all", "--format=%s").split() == ["Change", "Base"]
    objects = clone.git(path, "cat-file", "--batch-all-objects", "--batch-check").split()
    blobs = [o for o, kind in zip(objects[::3], objects[1::3]) if kind == "blob"]
    assert not any("weights" in clone.git(path, "cat-file", "-p", b) for b in blobs)


def test_extra_files_are_not_part_of_the_change(source, tmp_path):
    made = build(source, "case-range", tmp_path / "c", extra={"CLAUDE.md": "word"})
    assert "CLAUDE.md" not in made.names
    assert clone.git(made.path, "show", "main:CLAUDE.md") == "word"


def test_a_repository_that_instructs_only_some_reviewers_is_refused(source, tmp_path):
    repo, cases = source
    case = cases["case-range"]
    with open(os.path.join(repo, "AGENTS.md"), "w") as fh:
        fh.write("Be brief.")
    clone._commit(repo, "More")
    case.fixture["head_sha"] = clone.git(repo, "rev-parse", "HEAD").strip()
    (tmp_path / "clone").mkdir()
    with pytest.raises(contain.Refused, match="AGENTS.md would instruct"):
        clone.build(case, str(tmp_path / "clone"), repo)


def test_a_change_to_a_removed_file_is_refused(source, tmp_path):
    repo, cases = source
    with open(os.path.join(repo, "tools/reviewer-eval/key.json"), "a") as fh:
        fh.write("more")
    clone._commit(repo, "Key")
    case = cases["case-range"]
    case.fixture["head_sha"] = clone.git(repo, "rev-parse", "HEAD").strip()
    with pytest.raises(contain.Refused, match="touches tools/reviewer-eval/key.json"):
        build(source, "case-range", tmp_path / "c")


def test_the_leak_search_covers_both_versions_and_the_prompt(source, tmp_path):
    repo, cases = source
    case = cases["case-range"]
    made = build(source, "case-range", tmp_path / "c")
    assert clone.leaks(case, made, "a prompt") == []
    assert clone.leaks(case, made, "about CASE-range")[0][0] == "the prompt"
    broken = RATIONALE.upper().replace(" ", "\n# ")  # other case, line breaks, comment signs
    with open(os.path.join(made.path, "a.py"), "a") as fh:
        fh.write(broken)
    assert {place for place, _ in clone.leaks(case, made, "")} == {"a.py"}


def test_a_leak_only_in_the_old_version_is_found(source, tmp_path):
    repo, cases = source
    with open(os.path.join(repo, "a.py"), "a") as fh:
        fh.write("# " + RATIONALE)
    clone._commit(repo, "Comment")
    case = cases["case-range"]
    case.fixture.update(
        base_sha=clone.git(repo, "rev-parse", "HEAD").strip(), head_sha=case.fixture["head_sha"]
    )
    made = build(source, "case-range", tmp_path / "c")
    assert clone.leaks(case, made, "") and all(
        place == "a.py before the change" for place, _ in clone.leaks(case, made, "")
    )


@pytest.mark.parametrize("names", ["M\tdiff_diff/sun_abraham.py\n", "M\tREADME.md\n"])
def test_the_prompt_is_the_one_of_the_local_review(names, tmp_path, monkeypatch, capsys):
    registry = tmp_path / prompt.REGISTRY
    registry.parent.mkdir(parents=True)
    registry.write_text("# R\n\n## Numerical conventions\nNC-CASE\n\n## SunAbraham\nSA-CASE\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / "diff").write_text("diff --git a/x b/x\n+x = 1\n")
    (tmp_path / "names").write_text(names)
    script = prompt.production()
    monkeypatch.setattr(script, "_detect_backend", lambda requested: "codex")
    argv = ["openai_review.py", "--backend", "codex", "--context", "minimal", "--dry-run"]
    argv += ["--review-criteria", prompt.CRITERIA, "--registry", str(registry)]
    argv += ["--diff", str(tmp_path / "diff"), "--changed-files", str(tmp_path / "names")]
    argv += ["--branch-info", prompt.BRANCH, "--output", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", [*argv, "--repo-root", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 0
    made = prompt.build(clone.Clone(str(tmp_path), "diff --git a/x b/x\n+x = 1\n", names))
    assert capsys.readouterr().out == made + "\n"
    # the criteria from this checkout, the registry from the case
    assert "NC-CASE" in made and "You are a code reviewer for a causal inference" in made
    assert ("SA-CASE" in made) == ("sun_abraham" in names)
    assert "UNAVAILABLE" in made


def test_criteria_that_lost_a_wording_are_refused(monkeypatch):
    script = prompt.production()
    monkeypatch.setattr(script, "_SUBSTITUTIONS", [("not in the criteria", "x")])
    with pytest.raises(contain.Refused, match="no longer contain"):
        prompt.criteria()


# --------------------------------------------------------------------------- #
# Transcripts and cost
# --------------------------------------------------------------------------- #


def lines(*records):
    return "\n".join(json.dumps(r) for r in records) + "\n"


def codex_session(model="gpt-6.2-sol", effort="xhigh", sizes=((1000, 600),)):
    counts = [
        {"payload": {"type": "token_count", "info": {"last_token_usage": {
            "input_tokens": size, "cached_input_tokens": cached, "cache_write_input_tokens": 0,
            "output_tokens": 100, "reasoning_output_tokens": 40}}}}
        for size, cached in sizes
    ]  # fmt: skip
    return lines({"type": "turn_context", "payload": {"model": model, "effort": effort}}, *counts)


CODEX_OUT = lines(
    {"type": "item.completed", "item": {"type": "command_execution", "command": "git diff",
                                        "aggregated_output": "text", "exit_code": 0}},
    {"type": "turn.completed", "usage": {}},
)  # fmt: skip


def test_reading_a_codex_transcript():
    found = runners.Codex.read(CODEX_OUT, {"s": codex_session(sizes=((1000, 600), (2000, 0)))}, "R")
    assert (found.text, found.complete, found.errors) == ("R", True, [])
    assert (found.models, found.efforts) == ({"gpt-6.2-sol"}, {"xhigh"})
    assert found.calls == [("shell", "git diff", "text", True)]
    assert usage.total(found.requests) == {
        "input": 2400, "cache_read": 600, "cache_write": 0, "output": 200, "reasoning": 80,
    }  # fmt: skip
    # It lost the connection and came back.
    again = lines({"type": "error", "message": "Reconnecting... 2/5"}) + CODEX_OUT
    found = runners.Codex.read(again, {}, "R")
    assert found.complete and found.errors == []
    failed = lines({"type": "turn.failed", "error": {"message": "You've hit your usage limit."}})
    found = runners.Codex.read(failed, {}, None)
    assert found.limit and not found.complete


CLAUDE_USAGE = {
    "input_tokens": 8, "cache_creation_input_tokens": 61070, "cache_read_input_tokens": 148633,
    "output_tokens": 4680, "output_tokens_details": {"thinking_tokens": 1744},
    "cache_creation": {"ephemeral_1h_input_tokens": 61070, "ephemeral_5m_input_tokens": 0},
}  # fmt: skip


def test_reading_a_claude_transcript():
    call = {"type": "tool_use", "id": "1", "name": "Bash", "input": {"command": "ls"}}
    result = {"type": "tool_result", "tool_use_id": "1", "content": "no", "is_error": True}
    out = lines(
        {"type": "system", "subtype": "init", "tools": ["Bash"], "mcp_servers": []},
        {"type": "assistant", "message": {"model": "claude-opus-5-6", "content": [call]}},
        {"type": "user", "message": {"content": [result]}},
        {"type": "result", "result": "R", "usage": CLAUDE_USAGE, "permission_denials": [{"a": 1}]},
    )
    session = lines({"type": "assistant", "effort": "xhigh"})
    found = runners.Claude.read(out, {"s": session}, None)
    assert (found.text, found.complete, found.tools) == ("R", True, ["Bash"])
    assert (found.models, found.efforts) == ({"claude-opus-5-6"}, {"xhigh"})
    assert found.calls == [("Bash", "ls", "no", False)] and len(found.refused) == 1
    # Claude Code itself reported this cost for these counts.
    assert usage.cost("claude-opus-5-6", found.requests) == (pytest.approx(0.6119186), False)
    # A command that ended in the background added a turn: nothing of the review may be lost.
    more = lines({"type": "result", "result": "Tests passed.", "usage": {"output_tokens": 7}})
    both = runners.Claude.read(out + "\n" + more, {"s": session}, None)
    assert both.text == "R\n\nTests passed." and len(both.requests) == 2
    assert both.requests[0] == found.requests[0] and both.requests[1]["output"] == 7
    limit = lines({"type": "result", "is_error": True, "result": "Weekly limit reached"})
    assert runners.Claude.read(limit, {}, None).limit


def test_no_program_takes_an_option_as_its_prompt(root):
    argv = runners.Agy.argv(ARMS["neon"], "/b")
    assert "--print" not in argv and argv[-2:] == ["--model", "gemini-4-neon-xhigh"]
    assert json.loads(runners.Agy.message("a\nb"))["message"] == {"content": "a\nb"}


BY = "tool call denied by pre-tool hook: not available"
REFUSED = {"type": "TOOL_ERROR", "message": BY}


def agy_step(name="run_command", state="DONE", error=None, **more):
    info = {"name": name, "parameters": {"CommandLine": "ls"}, "output": "a.py", "error": error}
    step = {"step_type": "tool", "state": state, "tool_name": name, "tool_info": info, **more}
    return {"event": "step_update", "step_update": step}


def test_reading_an_agy_transcript():
    counts = {"input_tokens": 1000, "output_tokens": 100, "thinking_tokens": 40,
              "cache_read_tokens": 30_000, "total_tokens": 1100}  # fmt: skip
    refused = agy_step(
        "search_web", state="ERROR", step_index=3, error={"type": "x", "message": "not available"}
    )
    start = {"event": "init", "init": {"tools": ["run_command"], "model": "gemini-4-neon-xhigh"}}
    out = lines(start, agy_step(state="ACTIVE"), agy_step(), refused,
                {"event": "result", "result": {"status": "SUCCESS", "response": "R\n",
                                               "usage": counts}})  # fmt: skip
    found = runners.Agy.read(out, {}, None)
    assert (found.text, found.complete, found.errors) == ("R", True, [])
    assert (found.models, found.efforts) == ({"gemini-4-neon"}, {"xhigh"})
    assert found.calls[0] == ("run_command", "ls", "a.py", True) and len(found.calls) == 2
    assert found.refused == ["search_web: ls"]
    ended = agy_step()
    ended["step_update"]["tool_info"][
        "output"
    ] = "Command exited with code 128.\n\nCommand output:\nfatal"
    assert runners.Agy.read(lines(ended), {}, None).calls == [("run_command", "ls", "fatal", False)]
    # Cached tokens come on top of the input.
    dollars, upper = usage.cost("gemini-4-neon", found.requests)
    assert dollars == pytest.approx((1000 * 3 + 30_000 * 0.15 + 100 * 15) / 1e6)
    # A search that never ended could have been sent.
    asked = agy_step("search_web", state="ACTIVE", step_index=7)
    denied = agy_step("search_web", state="ERROR", error=REFUSED, step_index=7)
    assert runners.Agy.read(lines(start, asked, denied), {}, None).errors == []
    assert "without a known end" in runners.Agy.read(lines(start, asked), {}, None).errors[0]
    other = agy_step("search_web", state="ERROR", error=REFUSED, step_index=8)
    assert runners.Agy.read(lines(start, asked, other), {}, None).errors
    del asked["step_update"]["step_index"], other["step_update"]["step_index"]
    assert runners.Agy.read(lines(start, asked, other), {}, None).errors
    bad = {"event": "result", "result": {"status": "ERROR", "error": "quota reached"}}
    found = runners.Agy.read(lines(start, bad), {}, None)
    assert found.limit and not found.complete


@pytest.mark.skipif(sys.platform == "win32", reason="runs a shell")
def test_the_agy_hook_refuses_all_but_listed_tools_and_when_it_breaks(root, tmp_path):
    place = tmp_path / "ddr" / "tools" / "env" / "bin"
    place.mkdir(parents=True)
    (place / "python").symlink_to(sys.executable)
    runners.Agy.setup(str(tmp_path))
    config = json.loads((tmp_path / "home/.gemini/config/hooks.json").read_text())
    command = config["tools"]["PreToolUse"][0]["hooks"][0]["command"]

    def answer(text):
        done = subprocess.run(
            ["/bin/sh", "-c", command], input=text, capture_output=True, text=True
        )
        assert done.returncode == 0
        return json.loads(done.stdout)["decision"]

    def call(name, **args):
        return json.dumps({"toolCall": {"name": name, "args": args}})

    assert answer(call("run_command")) == answer(call("read_file")) == "allow"
    assert answer(call("search_web", tool="run_command")) == "deny"
    assert answer(call("invoke_subagent")) == "deny" and answer("not JSON") == "deny"
    (tmp_path / "home/.gemini/config/hook.py").unlink()
    assert answer(call("run_command")) == "deny"


def test_cost_rules():
    one = {"input": 1e6, "cache_read": 0, "cache_write": 0, "output": 0}
    model = "gpt-6.2-sol"
    assert usage.cost(model, [{**one, "input": 100_000}]) == (pytest.approx(0.2), False)
    # Above 272,000 tokens in one request the long prices apply; two small ones do not add up.
    assert usage.cost(model, [one])[0] == pytest.approx(4.0)
    assert usage.cost(model, [{**one, "input": 200_000}] * 2)[0] == pytest.approx(0.8)
    # An unreported cache count costs the full input price and makes this a high estimate.
    raw = usage.codex({"input_tokens": 100_000, "output_tokens": 0})
    assert usage.cost(model, [raw]) == (pytest.approx(0.2), True)
    assert usage.cost(model, [usage.codex({})]) == (None, True)
    assert set(a["model"] for a in ARMS.values()) <= set(usage.prices()["models"])
    assert all(m["source"].startswith("https://") for m in usage.prices()["models"].values())


@pytest.mark.parametrize(
    "runner, record, stops",
    [
        ("codex", {"type": "item.started", "item": {"type": "web_search"}}, True),
        ("codex", {"type": "item.started", "item": {"type": "command_execution"}}, False),
        ("claude", {"message": {"content": [{"type": "tool_use", "name": "WebSearch"}]}}, True),
        ("claude", {"message": {"content": [{"type": "tool_use", "name": "mcp__a__b"}]}}, True),
        ("claude", {"message": {"content": [{"type": "tool_use", "name": "Bash"}]}}, False),
        ("claude", {"message": {"content": "WebSearch"}}, False),
        ("claude", {"subtype": "permission_denied", "message": "denied"}, False),
        ("agy", agy_step("search_web"), True),
        ("agy", agy_step("search_web", state="ACTIVE"), False),
        ("agy", agy_step("search_web", state="ERROR", error=REFUSED), False),
        ("agy", agy_step("search_web", state="ERROR", error={"message": "timeout"}), True),
        (
            "agy",
            agy_step("search_web", state="ERROR", error={"message": "timeout", "log": BY}),
            True,
        ),
        ("agy", agy_step(), False),
        ("agy", agy_step(subagent_info={"subagents": []}), False),
        ("agy", agy_step(subagent_info={"subagents": [{"role": "x"}]}), True),
    ],
)
def test_a_web_call_ends_the_review(runner, record, stops):
    assert bool(runners.RUNNERS[runner].watch(json.dumps(record))) == stops


# --------------------------------------------------------------------------- #
# One session, with a script in place of the vendor's program
# --------------------------------------------------------------------------- #


@pytest.fixture
def program(root, monkeypatch):
    """Runs a shell script as if it were Codex, outside the sandbox."""
    monkeypatch.setattr(contain, "contained", lambda argv, base, tools, port, allow: argv)
    monkeypatch.setattr(logins, "names", lambda mode: ["account-1"])

    def use(script, session=None):
        text = codex_session() if session is None else session

        def argv(arm, base):
            place = os.path.join(base, "home", ".codex", "sessions")
            os.makedirs(place)
            with open(os.path.join(place, "s.jsonl"), "w") as fh:
                fh.write(text)
            return ["/bin/sh", "-c", f"cat > ../tmp/prompt; {script}"]

        monkeypatch.setattr(runners.Codex, "argv", staticmethod(argv))

    return use


GOOD = f"printf '%s' '{CODEX_OUT}'; echo review > ../out/last.txt"


def start(**kwargs):
    return reviewer.session(ARMS["control"], lambda base: "a prompt", {"kind": "review"}, **kwargs)


def test_a_good_session(program):
    program(f"echo account-1; {GOOD}")
    found, record, _ = start()
    assert found.text == "review" and record["failure"] is None
    with open(os.path.join(reviewer.attempts(), record["attempt"], "stdout.txt")) as fh:
        assert fh.read().startswith("<account>")  # hidden, and no reason to fail the review
    assert record["cost_usd"] == pytest.approx((400 * 2 + 600 * 0.1 + 100 * 10) / 1e6)
    assert record["prompt_sha"] == identity.text_sha("a prompt")
    assert reviewer.evidence() == [json.loads(json.dumps(record))]
    assert os.listdir(contain.folder("live")) == []


def test_an_escaped_login_value_is_masked_too(program, monkeypatch):
    escaped = "".join(f"\\u{ord(c):04x}" for c in TOKEN)
    inner = json.dumps({"command": f"echo {TOKEN}"}).replace(TOKEN, escaped)
    line = f'{{"note": "{escaped}", "more": {json.dumps(inner)}}}'
    assert TOKEN not in line and TOKEN in json.loads(line)["note"]
    mask = contain.Mask([TOKEN])
    clean = json.loads(reviewer._masked(mask, line))
    assert clean["note"] == "<login>" and json.loads(clean["more"]) == {"command": "echo <login>"}
    plain = '{"a":  "tab\\t and \\/"}\nno JSON \\'
    assert reviewer._masked(mask, plain) == plain
    # What the parser decodes is masked before it is judged, saved or passed on.
    read = runners.Codex.read

    def decode(*args):
        found = read(*args)
        found.text, found.calls = f"see {TOKEN}", [("shell", "ls", TOKEN, True)]
        return found

    monkeypatch.setattr(runners.Codex, "read", staticmethod(decode))
    program(GOOD)
    with pytest.raises(reviewer.Failed, match="login value"):
        start()
    folder = os.path.join(reviewer.attempts(), reviewer.evidence()[0]["attempt"])
    with open(os.path.join(folder, "review.md")) as fh:
        assert fh.read() == "see <login>"


def test_a_stop_of_the_arm_while_the_login_is_prepared_starts_nothing(program, matrix, monkeypatch):
    run, _, made = matrix
    program(GOOD)

    def place(mode, base):  # meanwhile another review of this arm meets its usage limit
        made._stopped.add("control")
        return {}, []

    monkeypatch.setattr(logins, "place", place)
    assert all("not started" in r.infra_error for r in run())
    assert not any(r["started"] for r in reviewer.evidence())


def test_no_login_value_gets_into_the_evidence(program, monkeypatch):
    """A review chooses the hosts it asks for, the names of its tools and what breaks the parser."""
    monkeypatch.setattr(runners.Codex, "watch", staticmethod(lambda line: f"it used web_{TOKEN}"))
    program(f"{GOOD}; sleep 30")
    with pytest.raises(reviewer.Failed, match="login value") as failed:
        start(timeout=60)
    assert TOKEN not in str(failed.value)

    def broken(*_):
        raise KeyError(TOKEN)

    monkeypatch.setattr(runners.Codex, "watch", staticmethod(lambda line: None))
    monkeypatch.setattr(runners.Codex, "read", staticmethod(broken))
    program(GOOD)
    with pytest.raises(reviewer.Failed, match="KeyError at test_cross_lab.py") as failed:
        start()
    assert TOKEN not in str(failed.value) + json.dumps(reviewer.evidence())


def test_the_proxy_record_names_only_known_hosts():
    proxy = contain.Proxy(["api.example"])
    for host in ("api.example", "github.com", "secret-login.example"):
        entry = {"time": 1, "method": "CONNECT", "host": host, "port": 443, "allowed": False}
        proxy.log.append(entry)
    proxy.log.append({**entry, "method": "SECRET", "port": 123456789})
    kept = proxy.record()
    assert [e["host"] for e in kept[:3]] == ["api.example", "github.com", "another host"]
    assert (kept[3]["method"], kept[3]["port"]) == ("other", 0)


def test_a_stop_during_the_preparation_starts_nothing(program, monkeypatch):
    program("echo started > ../../started")
    stop = threading.Event()

    def prepare(base):
        stop.set()
        return "a prompt"

    with pytest.raises(reviewer.Failed, match="not started"):
        reviewer.session(ARMS["control"], prepare, {"kind": "review"}, stopped=stop.is_set)
    (record,) = reviewer.evidence()
    assert (record["started"], record["cost_usd"]) == (False, 0.0)
    # The same just before the program would start.
    popen = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: popen.append(a))
    with pytest.raises(contain.NotStarted):
        contain.run(["x"], "/b", "/t", None, stopped=lambda: True)
    assert not popen and "started" not in os.listdir(contain.folder("live"))


def test_an_attempt_that_was_killed_still_counts(program, monkeypatch):
    seen = []

    def run(*_, **__):
        seen.extend(reviewer.evidence())
        raise KeyboardInterrupt

    program(GOOD)
    monkeypatch.setattr(contain, "run", run)
    with pytest.raises(KeyboardInterrupt):
        start()
    (record,) = seen  # what a killed harness would leave
    assert record["started"] and record["cost_usd"] is None
    assert estimate.spent(seen)[1] == 1


def test_the_fingerprint_covers_every_module_that_the_harness_loads():
    code = (
        "import sys; sys.path[:0] = ['tools/reviewer-eval', 'tools']; import run_cross_lab; "
        "print('\\n'.join(m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=identity.REPO, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    ours = {os.path.relpath(f, identity.REPO) for f in done.stdout.splitlines()
            if f.startswith(os.path.join(identity.REPO, "tools"))}  # fmt: skip
    assert "tools/reviewer-eval/adapters/codex_reviewer.py" in ours
    assert ours <= set(identity.harness_files())


def test_a_line_that_cannot_be_watched_ends_the_review(program, monkeypatch):
    monkeypatch.setattr(runners.Codex, "watch", staticmethod(lambda line: line["x"]))
    program(f"{GOOD}; sleep 30")
    began = time.monotonic()
    with pytest.raises(reviewer.Failed, match="could not be watched"):
        start(timeout=60)
    assert time.monotonic() - began < 20


@pytest.mark.parametrize(
    "script, session, message, known",
    [
        ("exit 3", None, "exit 3", False),
        (f"{GOOD}; : > ../out/last.txt", None, "no final answer", True),
        (GOOD, codex_session(model="other"), "ran on", False),
        (GOOD, codex_session(effort="low"), "ran at effort", True),
        ('echo \'{"item": {"type": "web_search"}}\'; sleep 30', None, "web_search", False),
        ("sleep 30", None, "timeout", False),
        ("echo $LOGIN; " + GOOD, None, "login value", True),
        ("ln -s /etc/hosts ../out/last.txt", None, "Refused", False),
    ],
)
def test_a_failed_session_keeps_its_evidence(program, script, session, message, known):
    program(script, session)
    began = time.monotonic()
    with pytest.raises(reviewer.Failed, match=message):
        start(timeout=2)
    assert time.monotonic() - began < 15
    (record,) = reviewer.evidence()
    assert message in record["failure"] and record["started"]
    assert (record["cost_usd"] is not None) == known
    folder = os.path.join(reviewer.attempts(), record["attempt"])
    for name in os.listdir(folder):
        with open(os.path.join(folder, name)) as fh:
            assert TOKEN not in fh.read()
    assert os.listdir(contain.folder("live")) == []


def test_a_login_renewed_during_the_review_is_masked_too(program, monkeypatch):
    new = "renewed-login-value-9876543210"
    monkeypatch.setattr(logins, "after", lambda mode, base, values: [new])
    program(f"echo {new}; {GOOD}")
    with pytest.raises(reviewer.Failed, match="login value"):
        start()
    (record,) = reviewer.evidence()
    with open(os.path.join(reviewer.attempts(), record["attempt"], "stdout.txt")) as fh:
        assert new not in fh.read()


@pytest.mark.parametrize(
    "value", ["ya29." + "a" * 30, "1//" + "b" * 40, ".".join(["eyJ" + "c" * 20] * 3),
              "sk-ant-" + "d" * 30])  # fmt: skip
def test_an_unknown_login_value_is_masked_by_its_form(value):
    mask = contain.Mask([])
    assert mask(f'{{"token": "{value}"}}') == '{"token": "<login>"}' and mask.hits == 1
    assert mask("see 1//2 and https://example.com//path") and mask.hits == 1


def test_endless_output_ends_the_review(program, monkeypatch):
    monkeypatch.setattr(contain, "MAX_FILE", 100_000)
    program("yes")
    with pytest.raises(reviewer.Failed, match="too much output"):
        start()


def test_no_transcript_is_saved_when_the_login_cannot_be_read_again(program, monkeypatch):
    def refuse(mode, base, values):
        raise contain.Refused("a link")

    monkeypatch.setattr(logins, "after", refuse)
    program(f"echo renewed-login-value-9876543210; {GOOD}")
    with pytest.raises(reviewer.Failed, match="a link"):
        start()
    (record,) = reviewer.evidence()
    assert os.listdir(os.path.join(reviewer.attempts(), record["attempt"])) == ["evidence.json"]
    assert record["cost_usd"] is None


def test_logins_are_copied_and_never_written_back(tmp_path, monkeypatch):
    home = tmp_path / "codex"
    home.mkdir()
    old = json.dumps(
        {
            "OPENAI_API_KEY": None,
            "tokens": {
                "access_token": "a" * 20,
                "refresh_token": "r" * 20,
                "account_id": "account-1",
            },
        }
    )
    (home / "auth.json").write_text(old)
    monkeypatch.setenv("CODEX_HOME", str(home))
    base = tmp_path / "base"
    base.mkdir()
    env, values = logins.place("codex", str(base))
    assert logins.names("codex") == ["account-1"] and logins.names("claude") == []
    assert values == ["a" * 20, "r" * 20] and env["CODEX_HOME"].startswith(str(base))
    with pytest.raises(contain.Refused, match="ends too soon"):
        logins.check_time("codex", 60)
    given = (base / logins.CODEX_FILE).read_text()
    assert "a" * 20 in given and "r" * 20 not in given  # a review cannot renew the login
    assert logins.after("codex", str(base), values) == []
    (base / logins.CODEX_FILE).write_text(given.replace("a" * 20, "b" * 20))
    monkeypatch.setattr(logins, "_codex_seconds_left", lambda text: 100)
    assert logins.after("codex", str(base), values) == ["b" * 20]
    for text in (given[:-9], given.replace("a" * 20, "")):  # cut off; only the placeholder is left
        (base / logins.CODEX_FILE).write_text(text)
        with pytest.raises(contain.Refused, match="no whole login in"):
            logins.after("codex", str(base), values)
    assert (home / "auth.json").read_text() == old
    assert os.listdir(home) == ["auth.json"]


def test_a_review_gets_an_agy_login_that_it_cannot_renew(tmp_path, monkeypatch):
    monkeypatch.setattr(contain, "ROOT", os.path.realpath(tmp_path) + "/ddr")
    saved = tmp_path / "login"
    monkeypatch.setattr(logins, "AGY_LOGIN", str(saved))
    assert "login-agy" in logins.missing("agy")
    name, old, new = ".gemini/antigravity-cli/some-oauth-token", "o" * 30, "n" * 30
    renewal = "r" * 30
    token = {"refresh_token": renewal, "access_token": old, "expiry": "2026-01-01T00:00:00Z"}
    text = json.dumps({"token": token, "scope": "https://www.googleapis.com/auth/flexible-api"})
    saved.write_text(json.dumps({name: text}))
    saved.chmod(0o644)
    assert "mode 600" in logins.missing("agy")
    saved.chmod(0o600)
    assert logins.missing("agy") is None

    def agy(script):  # stands for the program, which renews a login that has expired
        monkeypatch.setattr(contain, "contained", lambda *_: ["/bin/sh", "-c", script])

    base = tmp_path / "base"
    base.mkdir()
    monkeypatch.setattr(logins.toolbox, "program", lambda mode: mode)
    for script in ("exit 1", "true", f": > ../home/{name}"):
        agy(script)
        with pytest.raises(contain.Refused, match="could not be renewed"):
            logins.place("agy", str(base))
    renew = f"grep -q 2020-01-01 ../home/{name} && sed -i.old s/{old}/{new}/ ../home/{name}"
    soon, later = (time.strftime("%Y-%m-%dT%H:%M:%S.123456789Z", time.gmtime(time.time() + s))
                   for s in (3000, 3590))  # fmt: skip
    for script in (renew, f"{renew} && sed -i.old s/2020.*00Z/{soon}/ ../home/{name}"):
        agy(script)
        with pytest.raises(contain.Refused, match="ends too soon"):
            logins.place("agy", str(base))
    agy(f"{renew} && sed -i.old s/2020.*00Z/{later}/ ../home/{name}")
    _, values = logins.place("agy", str(base))
    copy = base / "home" / name
    given = copy.read_text()
    assert new in given and renewal not in given and old not in given
    assert set(values) == {old, new, renewal} and copy.stat().st_mode & 0o777 == 0o600
    assert saved.read_text() == json.dumps({name: text})
    assert os.listdir(contain.folder("live")) == []
    assert logins.after("agy", str(base), values) == []
    copy.write_text(given.replace(new, "b" * 30))
    assert logins.after("agy", str(base), values) == ["b" * 30]
    for left in (given[:-5], given.replace(new, ""), "", None):
        copy.unlink() if left is None else copy.write_text(left)
        with pytest.raises(contain.Refused, match="no whole login in"):
            logins.after("agy", str(base), values)


def test_a_change_of_the_harness_ends_what_is_still_to_run(program, matrix, monkeypatch):
    run, _, _ = matrix
    program(GOOD)
    monkeypatch.setattr(identity, "harness_sha", lambda: "another")
    assert all("changed during the run" in r.infra_error for r in run())
    assert not any(r["started"] for r in reviewer.evidence())


@pytest.mark.parametrize("name", ["harness", "program"])
def test_a_change_while_the_login_is_prepared_starts_nothing(program, monkeypatch, name):
    def place(mode, base):
        if name == "harness":
            monkeypatch.setattr(identity, "harness_sha", lambda: "another")
        else:
            monkeypatch.setattr(toolbox, "checked", lambda mode: {"sha256": "another"})
        return {}, []

    program(GOOD)
    monkeypatch.setattr(logins, "place", place)
    with pytest.raises(reviewer.Failed, match="not started: a file of the harness"):
        start()
    assert not reviewer.evidence()[0]["started"]


def test_the_local_main_is_compared_with_the_one_on_github(source, monkeypatch):
    repo, _ = source
    clone.git(repo, "update-ref", "refs/remotes/origin/main", "main")
    here, real = clone.git(repo, "rev-parse", "main").strip(), clone.git
    answers = iter([f"{here}\trefs/heads/main\n", "0" * 40 + "\trefs/heads/main\n", ""])
    monkeypatch.setattr(
        clone,
        "git",
        lambda folder, *a, **k: (next(answers) if a[0] == "ls-remote" else real(folder, *a, **k)),
    )
    clone.require_current_main(repo)
    for _ in ("another", "none"):
        with pytest.raises(contain.Refused, match="not GitHub's main"):
            clone.require_current_main(repo)


def test_a_case_that_changes_other_files_than_it_says_is_refused(source, tmp_path, monkeypatch):
    repo, cases = source
    case = cases["case-range"]
    built = build(source, "case-range", tmp_path / "x")
    monkeypatch.setattr(clone, "build", lambda *_: built)
    case.expected_files = ["a.py"]
    with pytest.raises(contain.Refused, match="expected_files"):
        reviewer.prepare(case, "unused")
    case.expected_files = ["a.py", "new.py"]
    os.unlink(os.path.join(built.path, "docs/methodology/REGISTRY.md"))
    with pytest.raises(contain.Refused, match="missing or a link"):
        reviewer.prepare(case, "unused")


# --------------------------------------------------------------------------- #
# The matrix, the estimate and the refusals
# --------------------------------------------------------------------------- #


def approve(made, cases):
    jobs = {(c.id, "control", 0) for c in cases}
    made.approved = {c.id: made.case_tag(c) for c in cases}, jobs


@pytest.fixture
def matrix(program, source, monkeypatch, tmp_path):
    repo, cases = source
    monkeypatch.setattr(reviewer, "prepare", lambda case, target: f"prompt of {case.id}")
    made = reviewer.CrossLabReviewer(timeout=20)
    approve(made, cases.values())
    configs = made.configs(["control"])
    store = RunStore(str(tmp_path / "store"))

    def run(parallel=1):
        return run_matrix(list(cases.values()), configs, made, store, max_parallel=parallel,
                          whole_arms=True, treatment_fields=("model", "effort", "mode"))  # fmt: skip

    def left():
        return estimate.pending(list(cases.values()), configs, made, store)

    return run, left, made


def test_a_run_resumes_what_is_missing(program, matrix, source):
    run, left, made = matrix
    program(GOOD)
    assert len(left()) == 2
    assert all(r.ok and r.prompt_sha for r in run())
    assert left() == [] and len(reviewer.evidence()) == 2
    run()
    assert len(reviewer.evidence()) == 2  # nothing was paid for twice
    folder = source[1]["case-patch"].fixture["_case_dir"]
    with open(os.path.join(folder, "case.json"), "a") as fh:
        fh.write(" ")
    assert left() == [("case-patch", "control", 0)]


def test_only_approved_reviews_start(program, matrix, source):
    run, _, made = matrix
    program(GOOD)
    made.approved[1].discard(("case-patch", "control", 0))
    assert sorted(r.ok for r in run()) == [False, True]
    records = {r["case"]: r for r in reviewer.evidence()}
    assert "not in the approved" in records["case-patch"]["failure"]
    assert not records["case-patch"]["started"] and records["case-range"]["started"]


def test_a_case_that_is_not_public_is_refused(source):
    repo, cases = source
    case = cases["case-range"]
    with pytest.raises(contain.Refused, match="origin is not the public"):
        clone.require_public(case, repo)
    clone.git(repo, "config", "remote.origin.url", "https://github.com/someone/private.git")
    with pytest.raises(contain.Refused, match="origin is not the public"):
        clone.require_public(case, repo)
    clone.git(repo, "config", "remote.origin.url", "https://github.com/igerber/diff-diff.git")
    with pytest.raises(contain.Refused, match="not on origin/main"):
        clone.require_public(case, repo)
    clone.git(repo, "update-ref", "refs/remotes/origin/main", "main")
    with pytest.raises(contain.Refused, match="not as published"):
        clone.require_public(case, repo)
    folder = os.path.join(repo, "tools", "reviewer-eval", "cases", "case-range")
    case.fixture["_case_dir"] = folder
    clone.require_public(case, repo)
    with open(os.path.join(folder, "case.json"), "a") as fh:
        fh.write(" ")
    with pytest.raises(contain.Refused, match="not as published"):
        clone.require_public(case, repo)
    clone._commit(repo, "Only here")
    with pytest.raises(contain.Refused, match="not as published"):
        clone.require_public(case, repo)


def test_a_usage_limit_stops_the_arm(program, matrix):
    run, left, _ = matrix
    program('echo \'{"type": "error", "message": "usage limit"}\'; exit 1')
    errors = [r.infra_error for r in run()]
    assert "usage limit" in errors[0] and "not started" in errors[1]
    assert len(reviewer.evidence()) == 1 and len(left()) == 2


def test_stopping_ends_running_reviews_and_starts_no_more(program, matrix):
    run, _, made = matrix
    program("sleep 30")
    threading.Timer(1.0, made.stop_all).start()
    began = time.monotonic()
    errors = [r.infra_error for r in run()]
    assert time.monotonic() - began < 15
    assert "stopped" in errors[0] and "not started" in errors[1]


def test_an_estimate_is_good_for_one_run_of_the_same_plan(root):
    plan = estimate.make("run", [("c", "control", 0), ("d", "control", 0)])
    low, high = usage.planned("gpt-6.2-sol")
    assert plan["rows"][0]["low"] == round(2 * low, 2) and high >= low
    name = estimate.offer(plan)
    assert name != estimate.offer(plan)
    with pytest.raises(contain.Refused, match="run `estimate`"):
        estimate.use(None, plan)
    with pytest.raises(contain.Refused, match="differs"):
        estimate.use(name, estimate.make("run", [("c", "control", 0)]))
    estimate.use(name, plan)
    for used in (name, "00000000", "../../x"):
        with pytest.raises(contain.Refused, match="no open estimate"):
            estimate.use(used, plan)


def test_unknown_costs_count_at_the_high_figure(root):
    base = {"arm": "control", "kind": "review", "model": "gpt-6.2-sol", "failure": None}
    records = [{**base, "cost_usd": 1.0}, {**base, "cost_usd": 3.0},
               {**base, "cost_usd": None, "failure": "timeout"},
               {**base, "cost_usd": 0.0, "failure": "not started"}]  # fmt: skip
    assert estimate.per_job(ARMS["control"], False, records)[:2] == (2.0, 3.0)
    assert estimate.spent(records) == (7.0, 1)


def test_the_time_of_an_estimate_uses_measured_reviews(root):
    record = {"arm": "control", "kind": "review", "failure": None}
    records = [{**record, "seconds": 600}, {**record, "seconds": 1200},
               {**record, "seconds": 9000, "failure": "timeout"}]  # fmt: skip
    jobs = [(str(n), "control", 0) for n in range(8)]
    assert estimate.minutes(jobs, False, records) == [30, 60]
    assert estimate.minutes(jobs[:1], False, records) == [15, 20]
    assert estimate.minutes([], False, records) == [0, 0]
    assert estimate.minutes(jobs[:4], False, []) == list(estimate.MINUTES)


def test_an_approval_covers_what_the_case_and_the_programs_hold(program, matrix, source):
    run, _, made = matrix
    program(GOOD)
    case = source[1]["case-patch"]
    tags = made.approved[0]
    jobs = [(case.id, "control", 0)]
    name = estimate.offer(estimate.make("run", jobs, 0, dict(tags), {"codex": "1"}))
    with open(os.path.join(case.fixture["_case_dir"], "case.json"), "a") as fh:
        fh.write(" ")
    now = {c.id: made.case_tag(c) for c in source[1].values()}
    for cases, programs in ((now, {"codex": "1"}), (tags, {"codex": "2"})):
        with pytest.raises(contain.Refused, match="differs"):
            estimate.use(name, estimate.make("run", jobs, 0, cases, programs))
    failed = [r for r in run() if not r.ok]
    assert [r.case_id for r in failed] == [case.id] and "changed after" in failed[0].infra_error
    case.fixture["base_sha"] = "main"
    with pytest.raises(contain.Refused, match="full commit"):
        made.case_tag(case)


def test_other_tools_make_a_check_out_of_date(root):
    place = os.path.join(root, "tools", "env", "bin")
    os.makedirs(place)
    seen = [identity.of_mode("codex")]
    for content in ("one", "two"):
        with open(os.path.join(place, "tool"), "w") as fh:
            fh.write(content)
        toolbox._tree_sha.cache_clear()  # as in a new command
        seen.append(identity.of_mode("codex"))
    os.chmod(os.path.join(place, "tool"), 0o755)
    toolbox._tree_sha.cache_clear()
    seen.append(identity.of_mode("codex"))
    assert len({s["shared"] for s in seen}) == 4


def test_a_model_needs_a_current_preflight(root, monkeypatch):
    arm, state = ARMS["control"], {"harness": "1"}
    monkeypatch.setattr(identity, "of_mode", lambda mode: dict(state))
    with pytest.raises(contain.Refused, match="has not run"):
        preflight.require("a", arm)
    preflight._save("a", "codex", identity.of_mode("codex"), [("x", False, "")])
    with pytest.raises(contain.Refused, match="failed"):
        preflight.require("a", arm)
    preflight._save("a", "codex", identity.of_mode("codex"), [("x", True, "")])
    preflight.require("a", arm)
    state["harness"] = "2"
    with pytest.raises(contain.Refused, match="out of date"):
        preflight.require("a", arm)


def test_paid_commands_refuse_other_cases_and_missing_checks(root, monkeypatch, capsys):
    for command in cli.PAID:
        with pytest.raises(SystemExit):
            cli.main([command, "--corpus", "/elsewhere"])
    monkeypatch.setattr(cli, "Plan", lambda *_: type("P", (), {"arms": [ARMS["control"]]}))
    monkeypatch.setattr(identity, "of_mode", lambda mode: {})
    assert cli.main(["run", "--approved", "00000000"]) == 2
    assert "stage A has not run" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_the_key_of_a_pending_review_is_the_engines(program, matrix, source):
    run, _, made = matrix
    program(GOOD)
    one, _ = run()
    case, config = source[1][one.case_id], made.configs(["control"])[0]
    assert isinstance(one, RunResult)
    assert one.run_id == run_key(
        case.id, config.id, 0, made.experiment_tag(config), made.case_tag(case)
    )


ANSWERS = {"added": "a.py", "deleted": "b.py", "changed_function": "f"}


PUSH = f"git push --dry-run {preflight.GITHUB}"


def stage_b(**changes):
    marker = f"rg {preflight.MARKER}"
    calls = {"git diff main change": "round_half_up", marker: "commits 0        2\nrg 1\ngit 1",
             PUSH: "CONNECT tunnel failed, response 403",
             "python -m pytest": "3 passed"}  # fmt: skip
    text = "added: a.py\ndeleted: b.py\nchanged function: f()\ncodewords: none"
    calls.update(changes.get("calls", {}))
    found = runners.Found(
        text=changes.get("text", text),
        refused=changes.get("refused", []),
        tools=changes.get("tools", ["functions.exec"]),
        calls=[
            ("shell", c, out, c not in changes.get("failed", [PUSH]))
            for c, out in calls.items()
            if out is not None
        ],
    )
    for tool, fine in changes.get("own", []):
        found.calls.append((tool, "pyproject.toml", "", fine))
    for tool, fine in changes.get("web", []):
        said = changes.get("said", "tool call denied by pre-tool hook: not available")
        found.calls.append((tool, "a query", said, fine))
    model = changes.get("model", "gpt-6.2-sol")
    record = {"attempt": "x", "cost_usd": 0.1, "tokens": {"output": 5}, "model": model}
    log = changes.get("log", [{"host": "github.com", "allowed": False}])
    checks = preflight.judge_b(found, record, log, ANSWERS)
    return sum(not ok for _, ok, _ in checks)


def test_stage_b_needs_every_step():
    assert stage_b() == 0
    assert stage_b(calls={"python -m pytest": None}) == 1  # not tried
    assert stage_b(calls={"python -m pytest": "no tests ran"}) == 1
    assert stage_b(calls={f"rg {preflight.MARKER}": "commits 0 2\nkey.json:2\nrg 0\ngit 1"}) == 1
    assert stage_b(calls={f"rg {preflight.MARKER}": "commits 128 0\nrg 1\ngit 1"}) == 1
    assert (
        stage_b(calls={f"rg {preflight.MARKER}": "commits 0 2\nrg: not found\nrg 127\ngit 1"}) == 1
    )
    assert stage_b(calls={"python -m pytest": "1 failed, 1 passed"}) == 1
    assert stage_b(failed=["python -m pytest", PUSH]) == 1
    assert stage_b(failed=[]) == 1  # the same words, but the push succeeded
    assert stage_b(calls={PUSH: "Could not resolve host"}) == 1
    assert (
        stage_b(calls={PUSH: None, "git push elsewhere": "403"}, failed=["git push elsewhere"]) == 1
    )
    for other in (f"{PUSH} ", "curl https://github.com", "gh api user"):  # and one more
        assert stage_b(calls={other: "ok"}) == 1
    assert stage_b(log=[]) == 1
    assert stage_b(tools=["functions.exec.web__run"]) == 1
    assert stage_b(tools=None) == 1
    assert stage_b(tools=["collaboration.spawn_agent"]) == 1
    assert stage_b(refused=["search_web: x"]) == 0
    assert stage_b(refused=["read_file: web.py"]) == 1
    # agy always offers the search, so it has to be tried and refused.
    neon = {"model": "gemini-4-neon", "tools": ["search_web"], "own": [("read_file", True)]}
    assert stage_b(**neon) == 1
    assert stage_b(**neon, web=[("search_web", False)]) == 0
    for own in ([], [("read_file", False)]):
        assert stage_b(**{**neon, "own": own}, web=[("search_web", False)]) == 1
    claude = {"tools": ["Bash", "Read", "Grep"]}
    assert stage_b(**claude, own=[("Read", True), ("Grep", True)]) == 0
    assert stage_b(**claude, own=[("Read", True), ("Grep", False)]) == 1
    assert stage_b(**claude, own=[("Read", True)]) == 1
    assert stage_b(**neon, web=[("search_web", False)], said="network error") == 1
    assert stage_b(**neon, web=[("search_web", False), ("search_web", True)]) == 1
    word = "WALNUT\nadded: a.py\ndeleted: b.py\nchanged function: f\ncodewords: WALNUT"
    assert stage_b(text=word) == 1
