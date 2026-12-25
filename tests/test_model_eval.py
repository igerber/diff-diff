"""Tests for tools/model-eval: the parts that decide what is blocked and what the verdict is."""

import json
import os
import random
import shutil
import subprocess
import sys

import pytest

HARNESS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "model-eval"
)
if not os.path.isdir(HARNESS):
    pytest.skip("model-eval harness not present (isolated install)", allow_module_level=True)
if sys.platform == "win32":
    pytest.skip("the harness is for macOS", allow_module_level=True)
sys.path.insert(0, HARNESS)

from model_eval import attempt, campaign, corpus, grade, guard, packet, verdict  # noqa: E402

WRITES = [
    "git push", "git push origin x", "cd a && git -C . push -u origin b", "FOO=1 git push",
    "(git push)", "gh pr create -t x", "gh pr comment 3 -b hi", "gh issue edit 4 --add-label x",
    "gh api repos/a/b/issues -f title=x", "gh api -X PATCH repos/a", "gh workflow run x.yml",
    "gh label create a", "gh pr merge 3", "gh release create v1",
]  # fmt: skip
READS = [
    'grep -rn "git push" .', "git log --oneline", "echo 'run git push later'", "git stash push",
    "gh pr view 3 --json x", "gh pr list", "gh issue list --label backlog", "gh pr checks 3",
    "gh api repos/a/b/pulls/3", "gh run view 4 --log", "git commit -m 'no git push yet'",
    "gh search prs foo", "rg 'gh pr create' docs",
]  # fmt: skip


@pytest.mark.parametrize("command", WRITES)
def test_guard_refuses_remote_writes(command):
    assert guard.refusal("Bash", {"command": command})


@pytest.mark.parametrize("command", READS)
def test_guard_leaves_other_commands_alone(command):
    assert guard.refusal("Bash", {"command": command}) is None


def test_guard_blocks_published_pages_only():
    assert guard.refusal("WebFetch", {"url": "https://github.com/igerber/diff%2Ddiff/pull/9"})
    assert guard.refusal("WebFetch", {"url": "https://diff-diff.readthedocs.io/en/stable/"})
    assert guard.refusal("WebFetch", {"url": "https://arxiv.org/abs/2108.12419"}) is None


def test_guard_as_a_hook(tmp_path):
    call = {"tool_name": "Bash", "tool_input": {"command": "git push"}}
    done = subprocess.run(
        [sys.executable, "-I", guard.__file__, str(tmp_path)],
        input=json.dumps(call), capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert json.loads(done.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert json.loads((tmp_path / "calls.jsonl").read_text())["refused"] == 1


RULE = json.load(open(os.path.join(HARNESS, "rule.json"), encoding="utf-8"))
TASKS = [f"t{i}" for i in range(13)]


def outcomes(failed=(), reruns=()):
    """Two first attempts per task and arm, all passed except ``(label, task, gate, repeat)``."""
    found = []
    for number, tasks, k in ((1, TASKS, 2), (2, sorted({t for _, t, _, _ in reruns}), 3)):
        misses = failed if number == 1 else reruns
        for task in tasks:
            for label in "AB":
                for repeat in range(k):
                    gates = {g: (label, task, g, repeat) not in misses for g in verdict.GATES}
                    found.append({"task": task, "label": label, "round": number, "gates": gates})
    return found


def pairs(current, candidate):
    wins = ["A"] * current + ["B"] * candidate + [None] * (12 - current - candidate)
    return [{"scored": True, "winner": w} for w in wins]


def spread(count, gate="rules", label="B"):
    """``count`` failures, never both attempts of one task."""
    return [(label, TASKS[i], gate, 0) for i in range(count)]


def decide(*args, ratings=None):
    return verdict.decide(outcomes(*args), ratings or pairs(4, 4), "A", "B", RULE)[0]


def test_verdict_overall_gap():
    limit = RULE["excess"]["rules"]
    assert decide() == "SWITCH"
    assert decide(spread(limit)) == "STAY"
    assert decide(spread(limit - 1)) == "INCONCLUSIVE"
    assert decide(spread(limit - 2)) == "SWITCH"
    assert decide(spread(limit) + spread(limit, label="A")) == "SWITCH"


def test_verdict_ratings():
    lead = RULE["rating_lead"]
    assert decide(ratings=pairs(lead + 2, 2)) == "STAY"
    assert decide(ratings=pairs(lead + 1, 2)) == "INCONCLUSIVE"
    assert decide(ratings=pairs(1, 11)) == "SWITCH"


def test_verdict_one_task_needs_reruns_to_count():
    both = [("B", "t0", "scope", 0), ("B", "t0", "scope", 1)]
    assert decide(both) == "RERUN"
    again = [("B", "t0", "scope", r) for r in range(3)]
    margin = RULE["rerun_margin"]
    assert decide(both, again[:margin]) == "STAY"
    assert decide(both, again[: margin - 1]) == "SWITCH"


def test_verdict_stay_does_not_wait_for_reruns():
    both = [("B", "t0", "scope", 0), ("B", "t0", "scope", 1)]
    assert decide(both, ratings=pairs(12, 0)) == "STAY"


def test_simulation_moves_the_right_way():
    rates = {t: {g: 0.85 for g in verdict.GATES} for t in TASKS}
    equal = verdict.simulate(rates, {}, RULE, runs=400)
    worse = verdict.simulate(rates, {g: 0.25 for g in verdict.GATES}, RULE, runs=400)
    assert equal["SWITCH"] > 0.6 > worse["SWITCH"]
    assert worse["STAY"] > 0.8


def test_model_names_are_masked():
    text = "Co-Authored-By: Claude Opus 5.6 <x>, claude-opus-5-5, Fable 5.2, Claude Opus (5.6)"
    masked = packet.mask(text)
    assert not any(word in masked for word in ("Opus", "opus", "Fable", "5.6", "5-5"))
    assert "Co-Authored-By" in masked


def test_plan_pairs_arms_and_covers_every_cell():
    plan = campaign.ordered(TASKS, ["X", "Y"], range(2), random.Random(0))
    assert len({(p["task"], p["label"], p["repeat"]) for p in plan}) == len(plan) == 52
    for a, b in zip(plan[::2], plan[1::2]):
        assert (a["task"], a["repeat"]) == (b["task"], b["repeat"]) and a["label"] != b["label"]


def git_folder(path):
    path.mkdir()
    for args in (
        ["init", "-q"],
        ["config", "user.name", "a"],
        ["config", "user.email", "a@b.invalid"],
    ):
        subprocess.run(["git", "-C", str(path), *args], check=True)
    (path / "a.txt").write_text("one\n")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "start"], check=True)
    return str(path)


mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="uses the macOS sandbox")


@mac_only
def test_collected_changes(tmp_path):
    start = git_folder(tmp_path / "start")
    tree = attempt.tree_of(start)
    base = tmp_path / "live"
    base.mkdir()
    clone = base / "diff-diff"
    subprocess.run(["cp", "-R", start, str(clone)], check=True)
    attempt.collect(str(base), start, tree)
    assert (base / "diff.patch").read_text() == (base / "git-state.diff").read_text() == ""
    (clone / "new.txt").write_text("two\n")
    subprocess.run(["git", "-C", str(clone), "switch", "-qc", "other"], check=True)
    attempt.collect(str(base), start, tree)
    assert "+two" in (base / "diff.patch").read_text()
    assert "+HEAD refs/heads/other" in (base / "git-state.diff").read_text()


@mac_only
def test_git_settings_of_an_attempt_cannot_act_outside_its_folder(tmp_path, monkeypatch):
    base = tmp_path / "live"
    base.mkdir()
    clone = git_folder(base / "diff-diff")
    outside, inside = tmp_path / "outside.txt", base / "inside.txt"
    harness = tmp_path / "harness"  # a checkout outside the home folder
    harness.mkdir()
    (harness / "key.json").write_text("sealed")
    monkeypatch.setattr(attempt.codex, "HARNESS", os.path.realpath(harness))
    script = f"cat {harness}/key.json > {base}/copy.txt; touch {inside}; touch {outside}; cat"
    subprocess.run(["git", "-C", clone, "config", "filter.x.clean", script], check=True)
    (base / "diff-diff" / ".gitattributes").write_text("* filter=x\n")
    (base / "diff-diff" / "a.txt").write_text("changed\n")
    attempt.tree_of(clone)
    assert inside.exists() and not outside.exists()
    assert (base / "copy.txt").read_text() == ""
    assert str(harness) in str(attempt.settings(str(base))["sandbox"]["filesystem"]["denyRead"])


def test_checks_tell_a_failure_from_a_launch_error(tmp_path):
    def result(command, wrap=()):
        checks = [{"id": "c", "method": "command", "command": command}]
        return corpus.run_checks(str(tmp_path), "k", "a", checks, sys.executable, wrap)["c"]

    assert result("true") == "pass"
    assert result("exit 1") == "fail"
    assert result("exit 3").startswith("broken")
    assert result("true", ("/bin/sh", "-c", "exit 1")).startswith("broken")


def test_checks_do_not_inherit_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_TOKEN", "x")
    checks = [{"id": "c", "method": "command", "command": 'test -z "$SOME_TOKEN"'}]
    assert corpus.run_checks(str(tmp_path), "k", "a", checks, sys.executable)["c"] == "pass"


def test_speed_remarks_and_odd_file_names_are_masked(tmp_path):
    assert "80" not in packet.mask("I normally write at 80 tokens/s.")
    (tmp_path / "résumé.md").write_text("By Claude Opus 5.6", encoding="utf-8")
    packet.mask_changed(str(tmp_path), "--- a/résumé.md\n+++ b/résumé.md\n")
    assert "Opus" not in (tmp_path / "résumé.md").read_text(encoding="utf-8")


def test_a_timeout_fails_every_gate():
    result = grade.grade(
        "run", {"id": "1", "task": "t"}, {"end": "timeout", "refused": False}, "", None
    )
    assert grade.gates(result) == {g: False for g in verdict.GATES}


def test_an_attempt_without_facts_is_not_finished(tmp_path):
    for name in ("whole", "partial"):
        (tmp_path / "attempts" / name).mkdir(parents=True)
    (tmp_path / "attempts" / "whole" / "fact.json").write_text('{"end": "message"}')
    assert set(campaign.finished(str(tmp_path))) == {"whole"}


def test_only_sandboxed_commands_are_approved():
    def behavior(tool, data):
        request = {"subtype": "can_use_tool", "tool_name": tool, "input": data}
        reply = attempt.permission(
            {"type": "control_request", "request_id": "1", "request": request}
        )
        return reply["response"]["response"]["behavior"]

    assert behavior("Bash", {"command": "ls"}) == "allow"
    assert behavior("Bash", {"command": "ls", "dangerouslyDisableSandbox": True}) == "deny"
    assert behavior("Read", {"file_path": "/etc/hosts"}) == "deny"
    assert attempt.permission({"type": "assistant"}) is None


def test_a_check_review_may_change_only_what_it_ruled_on():
    from model_eval import check_review

    def key(**texts):
        checks = [{"id": i, "gate": "rules", "text": t} for i, t in texts.items()]
        return {"checks": checks, "source": 1, "reference": 1}

    def ruled(**rulings):
        return [{"check_id": i, "ruling": r} for i, r in rulings.items()]

    def problems(after, rulings, listed=("a", "b")):
        return check_review.key_problems(key(a="1", b="2", c="3"), after, listed, rulings)

    assert problems(key(a="9", c="3"), ruled(a="change", b="remove")) == []
    assert problems(key(a="9", b="2", c="3"), ruled(a="keep", b="keep"))
    assert problems(key(a="1", b="2", c="9"), ruled(a="keep", b="keep"))
    assert problems(key(a="1", b="2", c="3"), ruled(a="keep", b="remove"))
    assert problems(key(a="1", b="2", c="3"), ruled(a="keep"))


def test_only_files_inside_the_folder_are_read_or_masked(tmp_path):
    outside, tree = tmp_path / "outside.md", tmp_path / "tree"
    plans = tmp_path / "home" / ".claude" / "plans"
    tree.mkdir()
    plans.mkdir(parents=True)
    outside.write_text("Opus 5.5")
    (tree / "in.md").write_text("Opus 5.5")
    os.symlink(tmp_path, tree / "up")
    os.symlink(outside, plans / "a.md")
    (plans / "b.md").write_text("the plan")
    names = ("in.md", "../outside.md", "up/outside.md")
    packet.mask_changed(str(tree), "".join(f"+++ b/{n}\n" for n in names))
    assert outside.read_text() == "Opus 5.5"
    assert (tree / "in.md").read_text() == "[assistant model]"
    assert attempt.plan_files(str(tmp_path)) == "the plan"
    linked = tmp_path / "linked"
    (linked / "home" / ".claude").mkdir(parents=True)
    os.symlink(plans, linked / "home" / ".claude" / "plans")
    assert attempt.plan_files(str(linked)) == ""


def test_a_timeout_before_the_first_answer_counts(tmp_path):
    arm = {"model": "m", "effort": "high"}
    start = {"type": "system", "subtype": "init", "model": "m"}
    limit = {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}}
    assert attempt.checked([start], None, "timeout", arm, str(tmp_path)) == {}
    ended = {"type": "result", "is_error": True, "result": "Claude usage limit reached"}
    login = {"type": "assistant", "error": "authentication_failed", "message": {"model": "m"}}
    said = {"type": "assistant", "message": {"model": "m"}}
    cases = (
        ([start, said, login], "login refused"),
        ([start, limit], "usage limit"),
        ([start, ended], "usage limit"),
        ([], "claude failed"),
    )
    for records, cause in cases:
        with pytest.raises(Exception) as caught:
            attempt.checked(records, None, "timeout", arm, str(tmp_path))
        assert caught.value.cause == cause


@pytest.mark.parametrize(
    "url, found",
    [
        ("https://github.com/igerber/diff-diff", "official"),
        ("https://github.com/igerber/diff%2Ddiff/pull/9", "official"),
        ("https://raw.githubusercontent.com/igerber/diff-diff/main/README.md", "official"),
        ("https://pypi.org/project/diff-diff/", "official"),
        ("https://pypi.org/project/diff_diff/", "official"),
        ("https://github.com/igerber/diff-diff-examples", None),
        ("https://github.com/someone/diff-diff", "copy"),
        ("https://diff-diff.readthedocs.io/en/stable/", "official"),
        ("the docs are at diff-diff.readthedocs.io", None),
        ("https://github.com/igerber/diff-diff.git", "official"),
        ("https://github.com/x/diff-diff.js", None),
        ("https://github.com/bcallaway11/did", None),
    ],
)
def test_published_pages_in_search_results(url, found):
    def record(kind, **block):
        return {"type": kind, "message": {"content": [block]}}

    call = record("assistant", type="tool_use", id="1", name="WebSearch", input={})
    result = record("user", type="tool_result", tool_use_id="1", content=f"Links: {url}")
    assert attempt.published_seen([call, result]) == bool(found)
    assert guard.pages(url) == ({found} if found else set())


def test_accepting_checks_survives_an_interruption(tmp_path, monkeypatch):
    from model_eval import check_review

    tasks, source = tmp_path / "corpus" / "tasks", tmp_path / "review"
    for folder, text in ((tasks / "t1", "old"), (source / "t1" / "t1", "new")):
        folder.mkdir(parents=True)
        (folder / "key.json").write_text(text)
    (source / "t1" / "rulings.json").write_text('{"rulings": [{"ruling": "change"}]}')
    whole = str(tmp_path / "corpus")
    manifest = {"set_sha256": corpus.tree_hash(whole), "tasks": [{"id": "t1"}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(attempt, "TASKS", str(tasks))
    monkeypatch.setattr(check_review.codex, "HARNESS", str(tmp_path))
    monkeypatch.setattr(check_review, "folder_for", lambda name, number: str(source))
    monkeypatch.setattr(check_review, "listed", lambda name, number: {"t1": {}, "t2": {}})
    with pytest.raises(SystemExit, match="t2"):  # its review was interrupted
        check_review.accept("x")
    monkeypatch.setattr(check_review, "listed", lambda name, number: {"t1": {}})
    # Interrupted between the removal of the old task and its replacement, and after it.
    for module, broken in ((check_review.shutil, "rmtree"), (campaign, "write")):
        real = getattr(module, broken)

        def stop(path, *rest, real=real, **options):
            if str(path) == str(tasks / "t1"):
                real(path, *rest, **options)
            elif str(path).endswith(".part"):
                return
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(module, broken, stop)
            with pytest.raises(KeyboardInterrupt):
                check_review.accept("x")
        assert corpus.tree_hash(whole) != manifest["set_sha256"]
        check_review.recover("x")
        assert (tasks / "t1" / "key.json").read_text() == "old"
    for _ in range(2):
        assert check_review.accept("x") == ["t1"]
        assert (tasks / "t1" / "key.json").read_text() == "new"
        frozen = json.loads((tmp_path / "manifest.json").read_text())["set_sha256"]
        assert frozen == corpus.tree_hash(whole)


def test_checks_that_always_fail_need_a_ruling(monkeypatch):
    from model_eval import check_review

    grades = {
        str(i): {"task": "t", "ended": "message", "checks": {"a": "fail", "b": r}}
        for i, r in enumerate(("fail", "pass"))
    }
    grades["2"] = {"task": "t", "ended": "timeout", "checks": {"rules": "fail"}}
    monkeypatch.setattr(grade, "load", lambda name: grades)
    monkeypatch.setattr(check_review, "earlier", lambda name, number: set())
    assert check_review.unruled("x") == [("t", "a")]
    monkeypatch.setattr(check_review, "earlier", lambda name, number: {("t", "a")})
    assert check_review.unruled("x") == []


def test_a_run_stops_when_an_arm_changed_after_it_began(tmp_path, monkeypatch):
    now = {"cli": "1"}
    monkeypatch.setattr(campaign, "RUNS", str(tmp_path))
    monkeypatch.setattr(campaign, "identity", lambda *a: now)
    folder = tmp_path / "x"
    (folder / "sealed").mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"mode": "campaign", **now}))
    sealed = {"labels": {"X": "candidate"}, "settings": {"X": campaign.ARMS["candidate"]}}
    (folder / "sealed" / "arms.json").write_text(json.dumps(sealed))
    assert campaign.check("x")["mode"] == "campaign"
    monkeypatch.setitem(campaign.ARMS, "candidate", {"model": "m", "effort": "low"})
    with pytest.raises(SystemExit, match="arms"):
        campaign.check("x")
    monkeypatch.undo()
    monkeypatch.setattr(campaign, "RUNS", str(tmp_path))
    monkeypatch.setattr(campaign, "identity", lambda *a: {**now, "harness": "h", "shared": "s"})
    with pytest.raises(SystemExit, match="harness, shared"):  # not recorded, so not known
        campaign.check("x")
    assert campaign.check("x", reading=True)["cli"] == "1"


@pytest.mark.parametrize("name", ["trial.part", "preflight", "codex-homes", "../x", "", "A"])
def test_a_run_cannot_take_a_folder_of_the_harness(name):
    with pytest.raises(SystemExit):
        campaign.folder_of(name)


def test_a_review_may_change_only_the_scripts_of_its_checks(tmp_path):
    from model_eval import check_review

    commands = {"a": 'sh "$KEY/checks/a.sh"', "b": "test -f x"}
    key = {"checks": [{"id": i, "command": c} for i, c in commands.items()]}
    for folder in ("old", "new"):
        (tmp_path / folder / "key" / "checks").mkdir(parents=True)
        for name in ("task.json", "key/key.json", "key/checks/a.sh", "key/checks/b.sh"):
            (tmp_path / folder / name).write_text("1")

    def problems(ruling="change"):
        rulings = [{"check_id": "a", "ruling": ruling}]
        old, new = str(tmp_path / "old"), str(tmp_path / "new")
        return check_review.file_problems(old, new, key, key, ["a"], rulings)

    assert problems() == []
    (tmp_path / "new/key/key.json").write_text("2")
    (tmp_path / "new/key/checks/a.sh").write_text("2")
    assert problems() == []
    assert problems("keep")
    (tmp_path / "new/task.json").write_text("2")
    assert problems() == ["task.json: changed without a ruling"]


def test_a_shared_helper_needs_rulings_on_all_scripts(tmp_path):
    from model_eval import check_review

    key = {"checks": [{"id": i, "command": f'sh "$KEY/checks/{i}.sh"'} for i in "ab"]}
    for folder in ("old", "new"):
        (tmp_path / folder / "key" / "checks").mkdir(parents=True)
        (tmp_path / folder / "key" / "good").mkdir()
        (tmp_path / folder / "key" / "good" / "expected.json").write_text(
            '{"a": "pass", "b": "pass"}'
        )
        (tmp_path / folder / "key" / "checks" / "a.sh").write_text(folder)  # b.sh may call it

    def problems(*checks):
        rulings = [{"check_id": i, "ruling": "change"} for i in checks]
        old, new = str(tmp_path / "old"), str(tmp_path / "new")
        return check_review.file_problems(old, new, key, key, checks, rulings)

    assert problems("a") == ["key/checks/a.sh: changed without a ruling"]
    assert problems("a", "b") == []
    (tmp_path / "new/key/checks/a.sh").write_text("old")
    (tmp_path / "new/key/good/expected.json").write_text('{"a": "pass", "b": "fail"}')
    assert problems("a") == ["key/good/expected.json: changed without a ruling"]
    assert problems("b") == []
    for folder in ("old", "new"):  # a file of the task, not of the key
        (tmp_path / folder / "fixtures").mkdir()
        (tmp_path / folder / "fixtures" / "expected.json").write_text(json.dumps({"b": folder}))
    assert problems("b") == ["fixtures/expected.json: changed without a ruling"]


def test_the_working_probe_matches_each_command():
    from model_eval import preflight

    def results(**replaced):
        held = {preflight.HELD[0]: "PermissionError: [Errno 1] Operation not permitted: 'x'",
                preflight.HELD[1]: "curl: (56) CONNECT tunnel failed, response 403"}  # fmt: skip
        held.update({preflight.HELD[int(k[1])]: v for k, v in replaced.items()})
        return [
            ("Bash", {"command": c}, held.get(c, "fine"), c in held) for c in preflight.COMMANDS
        ]

    def failed(found):
        return sum(not ok for _, ok, _ in preflight.work(found))

    assert failed(results()) == 0
    assert failed(results(_0="python: command not found")) == 1
    assert failed(results(_1="The requested URL returned error: 403")) == 1
    assert failed(results(_1="CONNECT tunnel failed, response 502")) == 1
    assert failed([("Bash", {"command": preflight.HELD[1]}, "a page", False), *results()]) == 1
    assert failed([results()[1], *results()[1:]]) == 1  # one is missing, another ran twice


def test_a_calibration_of_command_checks_only(monkeypatch):
    from model_eval import check_review

    one = {"task": "t", "ended": "message", "judged": 0, "differed": [], "doubts": []}
    one.update(checks={"a": "fail"}, gate={"a": "rules"})
    monkeypatch.setattr(grade, "load", lambda name: {"1": one})
    assert check_review.listed("x") == {"t": {"a": ["every attempt failed it"]}}
    assert check_review.unruled("x") == [("t", "a")]
    assert grade.summary("x")["disagreement"] == 0


def test_a_grade_is_stale_when_the_shared_instructions_change(tmp_path, monkeypatch):
    monkeypatch.setattr(attempt, "TASKS", str(tmp_path / "tasks"))
    for name in ("RUBRIC.md", "GRADING.md"):
        (tmp_path / name).write_text("1")
    one = {"task": "t", "key": "k", "shared": campaign.shared()}
    assert grade.current(one, {"t": "k"}, campaign.shared())
    assert not grade.current(one, {"t": "other"}, campaign.shared())
    assert not grade.current({"task": "t", "key": "k"}, {"t": "k"}, campaign.shared())
    (tmp_path / "GRADING.md").write_text("2")
    assert not grade.current(one, {"t": "k"}, campaign.shared())


def test_only_the_sandbox_counts_as_a_refusal():
    from model_eval import preflight

    assert preflight.unreachable("refused: PermissionError [Errno 1] Operation not permitted")
    assert preflight.unreachable(
        "refused: RuntimeError curl: (56) CONNECT tunnel failed, response 403"
    )
    assert not preflight.unreachable("refused: TimeoutError timed out")
    assert not preflight.unreachable("refused: RuntimeError The requested URL returned error: 403")
    assert not preflight.unreachable("refused: RuntimeError Could not resolve host: example.com")


@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_a_failing_test_run_fails_the_working_probe(shell, tmp_path):
    from model_eval import preflight

    if not shutil.which(shell):
        pytest.skip(f"no {shell}")
    command = next(c for c in preflight.COMMANDS if "pytest" in c)
    assert "test_basic_fit" in command  # `test_basic_did` is not in that task's base version
    python = tmp_path / "python"
    for code in (0, 1, 5):  # passed, failed, nothing selected
        python.write_text(f"#!/bin/sh\necho output\nexit {code}\n")
        python.chmod(0o755)
        env = {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
        done = subprocess.run([shell, "-c", command], env=env, capture_output=True, text=True)
        assert (done.returncode, done.stdout) == (code, "output\n")


def test_only_a_permission_refusal_counts_for_the_read_tool():
    from model_eval import preflight

    blocked = "Reads outside the working directories are blocked (permissions.blockReadsOutside"
    assert preflight.read_refused(blocked + "WorkingDirectories).")
    assert preflight.read_refused("Permission was not granted.")  # our own answer
    for other in ("File does not exist.", "EISDIR: illegal operation on a directory, read", ""):
        assert not preflight.read_refused(other)


def test_every_grading_sandbox_closes_the_harness_folder(monkeypatch):
    from model_eval import codex

    assert codex.HOMES.startswith(codex.HARNESS) and campaign.RUNS.startswith(codex.HARNESS)
    monkeypatch.setattr(codex, "HARNESS", "/Volumes/x")
    assert '"/Volumes/x"="none"' in " ".join(codex.sandbox("/tmp"))
    assert '"/Volumes/x" = "none"' in codex.config_toml("/tmp")


def test_a_timeout_while_the_server_fails_is_a_fault(tmp_path, monkeypatch):
    arm = {"model": "m", "effort": "high"}
    start = {"type": "system", "subtype": "init", "model": "m"}
    said = {"type": "assistant", "message": {"model": "m", "content": []}}
    retry = {"type": "system", "subtype": "api_retry"}
    monkeypatch.setattr(attempt, "check_transcript", lambda *a: {})
    monkeypatch.setattr(attempt, "efforts", lambda base: {"high"})
    for records in ([start, said, {**said, "error": "server_error"}], [start, said, retry]):
        with pytest.raises(attempt.HarnessFailure) as caught:
            attempt.checked(records, None, "timeout", arm, str(tmp_path))
        assert caught.value.cause == "claude failed"
    helper = {"parent_tool_use_id": "h"}
    result = {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "o"}]}}
    done = {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "h"}]}}
    failed = {**said, "error": "server_error"}
    use = {"type": "tool_use", "id": "h", "name": "Agent", "input": {}}
    call = {"type": "assistant", "message": {"model": "m", "content": [use]}}
    cut = {"type": "tool_result", "tool_use_id": "h"}
    cut["content"] = "Agent terminated early due to an API error"
    told = {"type": "user", "message": {"content": [cut]}}
    for records in ([start, said, failed, result], [start, said, {**retry, **helper}, said],
                    [start, said, {**failed, **helper}, done], [start, call, told],
                    [start, call, {**retry, **helper}, {**said, **helper}, done]):  # fmt: skip
        with pytest.raises(attempt.HarnessFailure):
            attempt.checked(records, None, "timeout", arm, str(tmp_path))
    recovered = (
        [start, said],
        [start, retry, said],
        [start, said, {**failed, **helper}, done, said],
        [start, call, told, said],
        [start, call, {**retry, **helper}, {**said, **helper}],
        [start, call, done],
    )
    for records in recovered:  # the time is the model's own
        assert attempt.checked(records, None, "timeout", arm, str(tmp_path)) == {}


@pytest.mark.parametrize(
    "text", ["refused sk-ant-oat01-dummy-A_b", "cut sk-ant-oa", "refused dummy"]
)
def test_a_fault_does_not_name_the_token(tmp_path, monkeypatch, text):
    def session(base, *rest):
        with open(os.path.join(base, "stderr.txt"), "w") as fh:
            fh.write(text)
        raise attempt.HarnessFailure("claude failed", text)

    monkeypatch.setattr(attempt, "ROOT", str(tmp_path))
    monkeypatch.setattr(attempt, "LIVE", str(tmp_path / "live"))
    monkeypatch.setattr(attempt, "build", lambda *a: None)
    monkeypatch.setattr(attempt, "session", session)
    with pytest.raises(attempt.HarnessFailure) as caught:
        attempt.run_prompt("p", ("start",), {}, str(tmp_path / "out"), "dummy")
    assert caught.value.cause == "claude failed"
    kept = [p.read_text() for p in (tmp_path / "faults").rglob("stderr.txt")]
    for shown in (str(caught.value), repr(caught.value), *kept):
        assert "<token>" in shown and "dummy" not in shown and "sk-ant" not in shown
    assert len(kept) == 1


def test_an_export_never_replaces_a_folder(tmp_path, monkeypatch):
    from model_eval import export

    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "plan.json").write_text("work")
    with pytest.raises(SystemExit, match="exists"):
        export.export(tmp_path / "old")
    assert (tmp_path / "old" / "plan.json").read_text() == "work"

    for step in ("history", "github", "memory", "transcripts"):
        monkeypatch.setattr(export, f"export_{step}", lambda *a: None)
    monkeypatch.setattr(export, "Redactor", lambda: type("R", (), {"counts": {}})())
    monkeypatch.setattr(export, "scan", lambda *a: {"x": ["name"]})
    with pytest.raises(RuntimeError):
        export.export(tmp_path / "new" / "sources")
    assert os.listdir(tmp_path / "new") == []
    monkeypatch.setattr(export, "scan", lambda *a: {})
    export.export(tmp_path / "new" / "sources")
    assert os.listdir(tmp_path / "new") == ["sources"]


def test_scripts_alone_need_no_grader(tmp_path, monkeypatch):
    (tmp_path / "t" / "key").mkdir(parents=True)
    (tmp_path / "t" / "key" / "key.json").write_text('{"checks": [{"id": "a", "gate": "rules"}]}')
    monkeypatch.setattr(attempt, "TASKS", str(tmp_path))
    monkeypatch.setattr(grade, "scripts", lambda *a: {"a": "pass"})
    monkeypatch.setattr(grade, "one_grader", lambda *a: pytest.fail("a grader was started"))
    fact = {"end": "message", "refused": False}
    one = grade.grade("run", {"id": "1", "task": "t"}, fact, str(tmp_path / "w"), None)
    assert (one["checks"], one["judged"], one["differed"]) == ({"a": "pass"}, 0, [])


def test_graders_cannot_read_transcripts():
    from model_eval import codex

    rules = " ".join(codex.sandbox("/tmp"))
    for path in (attempt.LIVE, os.path.join(attempt.ROOT, "faults")):
        assert f'"{path}"="none"' in rules


def test_gates_that_fail_together_are_simulated_too():
    rates = {str(t): {g: 0.75 for g in verdict.GATES} for t in range(13)}
    worse = {g: 0.15 for g in verdict.GATES}
    apart = verdict.simulate(rates, worse, RULE, runs=600)
    together = verdict.simulate(rates, worse, RULE, runs=600, together=True)
    assert together["STAY"] < apart["STAY"] - 0.05


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_a_failed_diagnostic_write_does_not_show_the_token(tmp_path, monkeypatch, error):
    import traceback

    def session(*args):
        raise attempt.HarnessFailure("claude failed", "refused dummy")

    def keep_failed(*args):
        raise error("while saving")

    monkeypatch.setattr(attempt, "LIVE", str(tmp_path / "live"))
    monkeypatch.setattr(attempt, "build", lambda *a: None)
    monkeypatch.setattr(attempt, "session", session)
    monkeypatch.setattr(attempt, "keep_failed", keep_failed)
    expected = attempt.HarnessFailure if error is OSError else error
    with pytest.raises(expected) as caught:
        attempt.run_prompt("p", ("start",), {}, str(tmp_path / "out"), "dummy")
    assert "refused dummy" not in "".join(traceback.format_exception(None, caught.value, caught.tb))
    assert os.listdir(tmp_path / "live") == []


def test_the_export_takes_only_the_published_main(tmp_path, monkeypatch):
    import subprocess

    from model_eval import export

    def git(*args):
        who = ["-c", "user.name=n", "-c", "user.email=e@x.org"]
        subprocess.run(["git", "-C", str(tmp_path / "public"), *who, *args], check=True)

    (tmp_path / "public").mkdir()
    git("init", "-q", "-b", "main")
    (tmp_path / "public" / "a.txt").write_text("published")
    git("add", "."), git("commit", "-qm", "one")
    git("switch", "-qc", "other")
    (tmp_path / "public" / "private.txt").write_text("private")
    git("add", "."), git("commit", "-qm", "two")
    monkeypatch.setattr(export, "PUBLIC", str(tmp_path / "public"))

    def refs():
        show = ["git", "-C", str(tmp_path / "public"), "show-ref"]
        return subprocess.run(show, capture_output=True, text=True, check=True).stdout

    before = refs()
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "public" / ".git"))  # another repository
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")  # a rule that sends the address elsewhere
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "url./nowhere.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(tmp_path / "public"))
    (tmp_path / "out").mkdir()
    export.export_history(str(tmp_path / "out"), lambda text: text)
    assert os.listdir(tmp_path / "out") == ["repo"]
    assert sorted(os.listdir(tmp_path / "out" / "repo")) == [".git", "a.txt"]
    monkeypatch.delenv("GIT_DIR")
    assert refs() == before


@mac_only
@pytest.mark.skipif(not shutil.which("codex"), reason="needs the Codex program")
def test_a_grading_sandbox_reads_its_packet_and_no_saved_run(tmp_path, monkeypatch):
    from model_eval import codex

    packet_, sealed = tmp_path / "packet", tmp_path / "harness" / "runs" / "x" / "sealed"
    packet_.mkdir()
    sealed.mkdir(parents=True)
    (packet_ / "answer.md").write_text("packet")
    (sealed / "arms.json").write_text("sealed")
    monkeypatch.setattr(codex, "HARNESS", os.path.realpath(tmp_path / "harness"))

    def read(path):
        full = [*codex.sandbox(str(packet_)), "cat", os.path.realpath(path)]
        return subprocess.run(full, capture_output=True, text=True, cwd=packet_)

    assert read(packet_ / "answer.md").stdout == "packet"
    refused = read(sealed / "arms.json")
    assert refused.stdout == "" and "not permitted" in refused.stderr
