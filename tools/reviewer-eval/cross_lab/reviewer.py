"""Runs one review and keeps the evidence, whether it worked or not.

``CrossLabReviewer`` is what ``eval_core.runner`` calls. Every attempt gets its own folder in
``results`` with the masked transcript and ``evidence.json``. The engine keeps the tokens of a
success only, so cost is added up from these files.
"""

import dataclasses
import json
import os
import re
import secrets
import tempfile
import threading
import time
import traceback

from adapters import corpus_loader, worktree
from eval_core.models import Config, ReviewOutput

from cross_lab import clone, contain, identity, logins, prompt, runners, toolbox, usage

TIMEOUT = 3600  # seconds, for every arm


class Failed(RuntimeError):
    """This review does not count."""


def attempts():
    return contain.folder("results", "attempts")


def evidence():
    """The saved facts of every attempt so far."""
    found = []
    for name in sorted(os.listdir(attempts())):
        path = os.path.join(attempts(), name, "evidence.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                found.append(json.load(fh))
    return found


def _save(target, record):
    """Whole or not at all, so that a crash cannot leave a file that nobody can read."""
    path = os.path.join(target, "evidence.json")
    with open(path + ".new", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    os.replace(path + ".new", path)


def _masked(mask, value):
    if isinstance(value, dict):
        return {_masked(mask, k): _masked(mask, v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_masked(mask, v) for v in value)
    return _masked_text(mask, value) if isinstance(value, str) else value


def _masked_text(mask, text):
    """JSON can write a login in other characters, so each line, and each text in it that is JSON
    itself, is also decoded and masked. A line without a login stays as it is."""
    lines = []
    for line in text.split("\n"):
        if "\\" in line and line.lstrip()[:1] in ("{", "["):
            try:
                data = json.loads(line)
                clean = _masked(mask, data)
                line = line if clean == data else json.dumps(clean)
            except (ValueError, RecursionError):
                pass
        lines.append(mask(line))
    return "\n".join(lines)


def _tokens(arm, found):
    """``{tokens, cost_usd, cost_upper}``; the cost is None when it is not known."""
    # Another model has other prices.
    known = found.complete and found.requests and found.models == {arm["model"]}
    dollars, upper = usage.cost(arm["model"], found.requests) if known else (None, True)
    return {"tokens": usage.total(found.requests), "requests": len(found.requests),
            "cost_usd": dollars, "cost_upper": upper}  # fmt: skip


def _judge(arm, found, reason, code, hits, said):
    """Why this review does not count, or None."""
    if hits:
        return "a login value was in the output"
    if reason:
        return reason
    if found.limit:
        return "usage limit"
    if code != 0 or found.errors:
        return f"exit {code}: {('; '.join(found.errors) or said)[-300:]}"
    if not found.complete or not found.text:
        return "no final answer"
    if found.models != {arm["model"]}:
        return f"ran on {sorted(map(str, found.models))} and not on {arm['model']}"
    if found.efforts != {arm["effort"]}:
        return f"ran at effort {sorted(map(str, found.efforts))} and not at {arm['effort']}"
    return None


def session(arm, prepare, facts, timeout=TIMEOUT, stopped=None, held=None):
    """One session of an arm. ``prepare(base)`` fills ``repo`` and returns the prompt.

    ``stopped()`` also ends a session that is running; ``held()`` only keeps it from starting.

    Returns ``(found, evidence, proxy log)`` or raises ``Failed``; the evidence is saved first.
    """
    runner = runners.RUNNERS[arm["mode"]]
    target = os.path.join(attempts(), time.strftime("%Y%m%dT%H%M%S-") + secrets.token_hex(3))
    os.mkdir(target, 0o700)
    record = {**facts, "arm": arm["id"], "model": arm["model"], "effort": arm["effort"],
              "program": toolbox.checked(arm["mode"]), "harness": identity.harness_sha(),
              "attempt": os.path.basename(target), "started": False, "seconds": 0,
              "failure": "the harness stopped", "cost_usd": 0.0, "cost_upper": False}  # fmt: skip
    found, mask = None, contain.Mask([])
    try:
        with contain.review_folder() as base:
            text = prepare(base)
            record["prompt_sha"] = identity.text_sha(text)
            login, values = logins.place(arm["mode"], base)
            mask = contain.Mask(values, logins.names(arm["mode"]))
            if hasattr(runner, "setup"):
                runner.setup(base)
            if hasattr(runner, "message"):
                text = runner.message(text)
            argv, allow = runner.argv(arm, base), identity.allowed(arm["mode"])
            with contain.Proxy(identity.hosts(arm["mode"])) as proxy:
                # All that decides what is sent has been read, so a later edit changes nothing.
                now = identity.harness_sha(), toolbox.checked(arm["mode"])
                if now != (record["harness"], record["program"]):
                    raise contain.NotStarted("a file of the harness or the program changed")
                if stopped and stopped():
                    raise contain.NotStarted("stopped before the program was started")
                record.update(started=True, cost_usd=None, cost_upper=True)
                _save(target, record)  # if we are killed, this attempt still counts as paid
                began = time.monotonic()
                try:
                    code, reason, stdout, stderr = contain.run(
                        argv, base, toolbox.tools(), proxy, text, {**runner.env, **login}, timeout,
                        runner.watch, stopped, allow, held,
                    )  # fmt: skip
                finally:
                    record["seconds"] = round(time.monotonic() - began, 1)
                    record["proxy"] = proxy.record()
            # The program may have renewed its login. If that cannot be read, no transcript is saved.
            mask.values += [v for v in logins.after(arm["mode"], base, values) if len(v) >= 16]
            stdout, stderr, reason = _masked(mask, (stdout, stderr, reason))
            for name, content in (("stdout.txt", stdout), ("stderr.txt", stderr)):
                with open(os.path.join(target, name), "w", encoding="utf-8") as fh:
                    fh.write(content)
            sessions = {n: _masked(mask, t or "") for n, t in runner.sessions(base).items()}
            with open(os.path.join(target, "sessions.jsonl"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(sessions.values()))
            last = _masked(mask, contain.collect(base, "out/last.txt") or "")
        found = runner.read(stdout, sessions, last)
        for field in dataclasses.fields(found):  # once more as decoded: this is saved and passed on
            setattr(found, field.name, _masked(mask, getattr(found, field.name)))
        record.update(_tokens(arm, found), refused=found.refused, exit=code,
                      failure=_judge(arm, found, reason, code, mask.hits, stderr.strip()))  # fmt: skip
        with open(os.path.join(target, "review.md"), "w", encoding="utf-8") as fh:
            fh.write(found.text)
    except contain.NotStarted as exc:
        record.update(started=False, cost_usd=0.0, cost_upper=False, failure=f"not started: {exc}")
    except (contain.Refused, OSError) as exc:
        record["failure"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # its text could quote the output, so only its place is kept
        where = traceback.extract_tb(exc.__traceback__)[-1]
        place = f"{os.path.basename(where.filename)}:{where.lineno}"
        record["failure"] = f"the harness stopped: {type(exc).__name__} at {place}"
    finally:
        record = _masked(mask, record)
        _save(target, record)
    if record["failure"]:
        raise Failed(f"{record['failure']} (see {target})")
    return found, record, record["proxy"]


class CrossLabReviewer:
    def __init__(self, timeout=TIMEOUT):
        self.timeout = timeout
        self._arms = {a["id"]: a for a in identity.arms()}
        self._stopped = set()  # arms that start nothing more
        self._ended = threading.Event()  # and running reviews end too
        self._prompts = {}
        self._harness, self._version = identity.harness_sha(), None
        self.approved = None  # ({case id: its tag}, jobs) of the estimate that got the yes

    def ended(self):
        return self._ended.is_set()

    def stop_all(self):
        self._ended.set()  # first, and without the lock: a signal can come at any point
        self._stopped |= set(self._arms)

    def configs(self, only=None):
        version = self.cli_version()
        return [Config(id=a["id"], model=a["model"], effort=a["effort"], mode=a["mode"],
                       sandbox="cross_lab", cli_version=version)
                for a in self._arms.values() if not only or a["id"] in only]  # fmt: skip

    def cli_version(self):
        if not self._version:  # this reads each program in full; `session` checks its own again
            modes = sorted({a["mode"] for a in self._arms.values()})
            self._version = "; ".join(f"{m}: {toolbox.checked(m)['version']}" for m in modes)
        return self._version

    def experiment_tag(self, config):
        arm = self._arms[config.id]
        return identity.text_sha({"arm": arm, **identity.of_mode(arm["mode"])})

    def case_tag(self, case):
        """What the case holds: its files name full commits, so they fix every byte sent."""
        folder = case.fixture["_case_dir"]
        for name in ("base_sha", "head_sha"):
            if not re.fullmatch(r"[0-9a-f]{40}", case.fixture.get(name) or "0" * 40):
                raise contain.Refused(f"{case.id}: {name} is not a full commit id")
        parts = {"case": toolbox.sha(os.path.join(folder, "case.json"))}
        if case.fixture["kind"] == "stored_patch":
            patch = worktree._resolve_patch_path(case.id, folder, case.fixture.get("patch"))
            parts["patch"] = toolbox.sha(patch)
        return identity.text_sha(parts)

    def check(self, case, arm, repeat):
        """Refuse what the approval does not cover. Asked after the case's files have been read."""
        tags, jobs = self.approved
        if (case.id, arm, repeat) not in jobs:
            raise contain.Refused(f"{case.id} on {arm} is not in the approved estimate")
        if self.case_tag(case) != tags[case.id]:
            raise contain.Refused(f"{case.id} changed after the approval")
        if identity.harness_sha() != self._harness:
            raise contain.Refused("a file of the harness changed during the run")

    def prompt_sha_for(self, case):
        if case.id not in self._prompts:
            with tempfile.TemporaryDirectory(prefix="ddr-") as place:
                self._prompts[case.id] = identity.text_sha(prepare(case, place))
        return self._prompts[case.id]

    def review(self, case, config, repeat):
        arm = self._arms[config.id]
        if config.id in self._stopped:
            raise Failed("not started: this arm was stopped before")

        def fill(base):
            text = prepare(case, os.path.join(base, "repo"))
            self.check(case, config.id, repeat)
            if config.id in self._stopped:  # by another review, while this one was prepared
                raise contain.NotStarted("this arm was stopped")
            return text

        try:
            found, record, _ = session(
                arm, fill,
                {"kind": "review", "case": case.id, "repeat": repeat}, self.timeout,
                self.ended, lambda: config.id in self._stopped,
            )  # fmt: skip
        except Failed as exc:
            if str(exc).startswith("usage limit"):
                with contain.STARTING:
                    self._stopped.add(config.id)
            raise
        kept = ("prompt_sha", "tokens", "cost_usd", "cost_upper", "attempt", "refused")
        return ReviewOutput(found.text, self.cli_version(), record["seconds"],
                            {k: record[k] for k in kept})  # fmt: skip


def prepare(case, target):
    """Fill ``target`` with the case's repository; returns the prompt. Refuses on a leak."""
    made = clone.build(case, target)
    wrong = corpus_loader._validate_touched_files(case, corpus_loader._post_diff_paths(made.names))
    if wrong:
        raise contain.Refused(f"{case.id}: {wrong}")
    text = prompt.build(made)
    found = clone.leaks(case, made, text)
    if found:
        raise contain.Refused(f"{case.id}: the answer key's words are in {found[0][0]}")
    return text
