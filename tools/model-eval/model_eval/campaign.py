"""A run: which attempts there are, which arm each label stands for, and running them.

Labels are assigned at random. The mapping is in ``sealed/arms.json``; only ``attempt.run``
and the verdict's last line use it. Everything printed or graded names labels at most.
"""

import collections
import functools
import hashlib
import json
import os
import random
import re
import secrets
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

from model_eval import attempt, codex, corpus

RUNS = os.path.join(codex.HARNESS, "runs")
ARMS = {
    "current": {"model": "claude-opus-5-5", "effort": "high"},
    "candidate": {"model": "claude-opus-5-6", "effort": "high"},
    "candidate-medium": {"model": "claude-opus-5-6", "effort": "medium"},
}
# These stop the whole queue and do not use up a retry: they hit every arm alike.
STOPPING = ("usage limit", "login refused", "no token")
VOID = "void"
RETRIES = 3
_lock = threading.Lock()


RESERVED = ("preflight", "codex-homes")


def folder_of(name):
    """The folder of a run; a name can be neither a folder the harness uses nor another run's."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or name in RESERVED:
        raise SystemExit(f"{name}: a run's name has small letters, digits and hyphens only")
    return os.path.join(RUNS, name)


def ordered(tasks, labels, repeats, rng, number=1):
    """Attempts in random order; the arms of one task and repeat run next to each other."""
    blocks = [(task, repeat) for repeat in repeats for task in tasks]
    rng.shuffle(blocks)
    plan = []
    for task, repeat in blocks:
        for label in rng.sample(labels, len(labels)):
            plan.append({"id": secrets.token_hex(4), "task": task, "label": label,
                         "repeat": repeat, "round": number})  # fmt: skip
    return plan


def shared():
    """What the grades of every task depend on: instructions, prompt, grader and its code."""
    digest = hashlib.sha256(f"{codex.MODEL} {codex.EFFORT}".encode())
    corpus_folder, here = os.path.dirname(attempt.TASKS), os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.join(corpus_folder, n) for n in ("RUBRIC.md", "GRADING.md")]
    paths += [os.path.join(here, n) for n in ("grade.py", "packet.py", "codex.py")]
    for path in (*paths, os.path.join(os.path.dirname(here), "prompts", "grade.md")):
        with open(path, "rb") as fh:
            digest.update(fh.read())
    return digest.hexdigest()


@functools.lru_cache(None)
def harness():
    """What an attempt runs with: the code that starts it and Claude Code itself."""
    digest, here = hashlib.sha256(), os.path.dirname(os.path.abspath(__file__))
    code = [os.path.join(here, n) for n in ("attempt.py", "guard.py", "gh_stub.py")]
    for path in (*code, attempt.CLI):
        with open(path, "rb") as fh:
            for part in iter(lambda: fh.read(1 << 20), b""):  # Claude Code has 340 MB
                digest.update(part)
    return digest.hexdigest()


def identity(reading=False):
    """What must not change between the first attempt and the verdict."""
    folders = [os.path.join(attempt.TASKS, t) for t in sorted(os.listdir(attempt.TASKS))]
    keys = "".join(corpus.tree_hash(os.path.join(f, "key")) for f in folders)
    tasks = "".join(corpus.tree_hash(f, skip="key") for f in folders)
    return {
        "cli": attempt.CLI_VERSION,
        **({} if reading else {"harness": harness()}),
        "current": ARMS["current"],
        "context": corpus.tree_hash(attempt.CONTEXT),
        "shared": shared(),
        "tasks": hashlib.sha256(tasks.encode()).hexdigest(),
        "keys": hashlib.sha256(keys.encode()).hexdigest(),
    }


def create(name, mode, arms, rule, k=2, seed=None):
    """``arms``: names in ARMS; a calibration names the same arm twice."""
    folder = folder_of(name) + ".part"  # renamed when it is whole
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(os.path.join(folder, "sealed"))
    seed = secrets.randbits(32) if seed is None else seed
    rng = random.Random(seed)
    labels = ["X", "Y", "Z"][: len(arms)]
    names = dict(zip(rng.sample(labels, len(labels)), arms))
    settings = {label: ARMS[arm] for label, arm in names.items()}
    write(folder, "sealed/arms.json", {"labels": names, "settings": settings, "seed": seed})
    write(folder, "run.json", {"mode": mode, "rule": rule, **identity()})
    plan = ordered(sorted(os.listdir(attempt.TASKS)), labels, range(k), rng)
    write(folder, "plan.json", plan)
    os.rename(folder, folder_of(name))
    return plan


def check(name, mode=None, reading=False):
    """The run's record; stops when it is another kind of run or its inputs changed.

    ``reading``: a finished run may lack what was not recorded yet when it was made.
    """
    record = corpus.load(os.path.join(folder_of(name), "run.json"))
    if mode and record["mode"] != mode:
        raise SystemExit(f"{name} is a {record['mode']} run, not a {mode} run")
    # An old run can still be read after the harness changed; it cannot go on.
    now = identity(reading)
    if reading:
        now = {k: v for k, v in now.items() if k in record and k != "shared"}
    changed = [k for k, v in now.items() if record.get(k) != v]
    sealed = corpus.load(os.path.join(folder_of(name), "sealed", "arms.json"))
    if any(sealed["settings"][label] != ARMS.get(arm) for label, arm in sealed["labels"].items()):
        changed.append("arms")  # the isolation check covers ARMS, not what an older run saved
    if changed and not (record["mode"] == "calibrate" and changed == ["keys"]):
        raise SystemExit(f"changed since {name} began: {', '.join(changed)}")
    return record


def write(folder, name, value):
    path = os.path.join(folder, name)
    with open(path + ".part", "w", encoding="utf-8") as fh:
        json.dump(value, fh, indent=1)
    os.replace(path + ".part", path)


def faults(folder):
    return attempt.read_jsonl(os.path.join(folder, "faults.jsonl"))


def finished(folder):
    """``{id: facts}`` of the attempts that are saved whole."""
    found, attempts = {}, os.path.join(folder, "attempts")
    for name in os.listdir(attempts) if os.path.isdir(attempts) else []:
        path = os.path.join(attempts, name, "fact.json")
        if os.path.exists(path):
            found[name] = corpus.load(path)
    return found


def execute(name, parallel=3, limit=None, say=print):
    """Run what is still missing. A fault is run again, up to RETRIES times in all."""
    folder = folder_of(name)
    settings = corpus.load(os.path.join(folder, "sealed", "arms.json"))["settings"]
    plan = corpus.load(os.path.join(folder, "plan.json"))
    done, stopped = finished(folder), []
    # Faults and voided attempts have separate limits, so that searching more costs no retries.
    used = collections.Counter(
        (f["id"], f["fault"] == VOID) for f in faults(folder) if f["fault"] not in STOPPING
    )
    todo = [p for p in plan if p["id"] not in done][:limit]
    attempt.install_tools()

    def one(item):
        while max(used[item["id"], v] for v in (True, False)) <= RETRIES and not stopped:
            target = os.path.join(folder, "attempts", item["id"])
            try:
                fact = attempt.run(item["task"], settings[item["label"]], target)
            except Exception as exc:  # whatever goes wrong outside the model is a fault
                cause = getattr(exc, "cause", "harness error")
                with _lock:
                    with open(os.path.join(folder, "faults.jsonl"), "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"id": item["id"], "fault": cause}) + "\n")
                    # The detail can name the model, so it goes to the sealed folder.
                    with open(os.path.join(folder, "sealed", "faults.txt"), "a") as fh:
                        fh.write(f"{item['id']} {type(exc).__name__} {exc}\n")
                    if cause in STOPPING:
                        stopped.append(cause)
                    else:
                        used[item["id"], cause == VOID] += 1
                say(f"{item['task']}: fault, {cause}")
                continue
            count = len(finished(folder))
            say(f"{count}/{len(plan)} {item['task']}: {fact['end']}, {fact['seconds']}s")
            return

    for task in sorted({p["task"] for p in todo}):
        attempt.prepare_task(task)
    with ThreadPoolExecutor(parallel) as pool:
        for result in [pool.submit(one, item) for item in todo]:
            result.result()
    missing = [p for p in plan if p["id"] not in finished(folder)]
    return {"stopped": stopped[:1], "missing": len(missing)}
