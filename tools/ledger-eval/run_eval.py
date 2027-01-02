"""Command line of the fit-ledger evaluation. See README.md for the order.

Run it with the evaluation venv's Python:
``~/.ar/env/bin/python tools/ledger-eval/run_eval.py <command>``
"""

import argparse
import contextlib
import itertools
import json
import os
import random
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _path in (HERE, os.path.join(REPO, "tools")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from ledger_eval import agent_run, judging, metrics, panel  # noqa: E402

RUNS = os.path.join(HERE, "runs")
PINS = os.path.join(HERE, "data_pins.json")
WHEEL_COMMIT = "756ce4aed"
# The first evaluation's sets, "pilot" and "main", are not here, so nothing writes to them.
BLOCKS = {"pilot-2": 2, "main-2": 20}
SECOND_JUDGE_BLOCKS = 5
PARALLEL = 4


def launch_order(blocks, seed=20261228):
    """The groups of each block in the order their agents start: balanced and fixed.

    Every six blocks use each of the six orders once, so no group is always
    first when a usage limit or the time of day matters.
    """
    draw, orders = random.Random(seed), []
    while len(orders) < blocks:
        six = list(itertools.permutations(agent_run.GROUPS))
        draw.shuffle(six)
        orders += six
    return orders[:blocks]


@contextlib.contextmanager
def exclusive(results_dir):
    """Only one process may write to a results folder at a time, and to no old set."""
    import fcntl

    # A link could lead to the folder of an old set
    if os.path.basename(results_dir) not in BLOCKS or os.path.islink(results_dir):
        sys.exit(f"{results_dir} is not one of the sets {sorted(BLOCKS)}: nothing was written")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "lock"), "a", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f"another process is using {results_dir}")
        yield


def run_set(name, runner=None, runs_root=RUNS, progress=print, blocks=None, parallel=PARALLEL):
    """Run one set of the matrix: every group once per block."""
    from eval_core.models import Case, Config
    from eval_core.runner import run_matrix
    from eval_core.store import RunStore, write_json

    results_dir = os.path.join(runs_root, name)
    with exclusive(results_dir):
        runner = runner or agent_run.AgentRunner(results_dir)
        blocks = blocks or BLOCKS[name]
        cases = [Case(id=f"block-{n:02d}", stratum=name) for n in range(1, blocks + 1)]
        groups = dict(zip([case.id for case in cases], launch_order(blocks)))
        configs = [
            Config(
                id=group,
                model=agent_run.MODEL,
                effort=agent_run.EFFORT,
                sandbox="claude-code-bash-sandbox",
                cli_version=agent_run.CLI_VERSION,
                variant=group,
            )
            for group in agent_run.GROUPS
        ]
        store = RunStore(os.path.join(results_dir, "results"))
        # Sorted as text, as run_matrix does with the key ``order`` below.
        names = [f"{case}.{group}" for case in sorted(groups) for group in groups[case]]

        def plan(keys):
            """Called with every run, in the drawn order, before the first one starts."""
            write_json(os.path.join(results_dir, "matrix.json"), keys)
            saved = [store.load(key) for key in keys]
            # The same rule as run_matrix: a run it skips must not be waited for.
            runner.start_in_order(
                [n for n, r in zip(names, saved) if not (r and r.ok and r.prompt_sha)]
            )

        return run_matrix(
            cases,
            configs,
            runner,
            store,
            k=1,
            max_parallel=parallel,
            progress=progress,
            treatment_fields=("variant",),
            order=lambda case, config, _: (case.id, groups[case.id].index(config.id)),
            on_plan=plan,
        )


def load_runs(name, runs_root=RUNS):
    """The finished runs of a set's matrix: ``{run id: run}``, and what is missing."""
    from eval_core.store import RunStore, read_json

    results_dir = os.path.join(runs_root, name)
    store = RunStore(os.path.join(results_dir, "results"))
    runs, missing = {}, []
    for key in read_json(os.path.join(results_dir, "matrix.json")):
        stored = store.load(key)
        if stored is None or not stored.ok:
            missing.append(key)
            continue
        folder = os.path.join(results_dir, "attempts", stored.usage["folder"])
        try:
            results = json.loads(
                agent_run.read_agent_file(os.path.join(folder, "work"), "results.json") or ""
            )
        except ValueError:
            results = None
        runs[key] = {
            "block": stored.case_id,
            "group": stored.config_id,
            "folder": folder,
            "usage": stored.usage,
            "seconds": stored.latency_s,
            "report": stored.review_markdown,
            "results": results,
            "events": agent_run.read_jsonl(os.path.join(folder, "log", "events.jsonl")),
            "judge": None,
        }
    return runs, missing


def judge_path(name, key, model, runs_root=RUNS):
    return os.path.join(runs_root, name, "judge", f"{key}.{model}.json")


def load_judge(path, model):
    """A stored answer, if it was made by the current judge.

    The answer about missed fits is left out when its own prompt has changed.
    """
    if not os.path.exists(path):
        return None
    answer = json.loads(agent_run.read_text(path))
    if answer.get("identity") != judging.identity(model):
        return None
    if (answer.get("missed") or {}).get("prompt") != judging.missed_prompt_sha():
        answer.pop("missed", None)
    return answer


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_data(args):
    data = os.path.join(HERE, "data")
    pins = panel.build(os.path.join(data, "sources"), os.path.join(data, "state_panel.csv"))
    print(f"panel: {pins['rows']} rows, {panel.check_pins(pins, PINS)}")
    dictionary = {"sha256": agent_run.sha256_file(os.path.join(HERE, "prompts/DATA_DICTIONARY.md"))}
    print(f"dictionary: {panel.check_pins(dictionary, PINS, 'dictionary')}")
    wheel = agent_run.wheel_path()
    pin = {
        "file": os.path.basename(wheel),
        "sha256": agent_run.sha256_file(wheel),
        "commit": WHEEL_COMMIT,
    }
    print(f"wheel: {panel.check_pins(pin, PINS, 'wheel')}")
    agent_run.install_recorder()
    print("recorder installed")


def check_ready():
    """Stop unless the venv and the pinned inputs are the recorded ones."""
    problems = agent_run.check_env()
    pins = json.loads(agent_run.read_text(PINS))
    for path, pinned in (
        (os.path.join(HERE, "data", "state_panel.csv"), pins["data"]["panel"]),
        (os.path.join(HERE, "prompts", "DATA_DICTIONARY.md"), pins["dictionary"]["sha256"]),
        (agent_run.wheel_path(), pins["wheel"]["sha256"]),
    ):
        if agent_run.sha256_file(path) != pinned:
            problems.append(f"{os.path.basename(path)} differs from data_pins.json")
    if problems:
        sys.exit("not ready:\n- " + "\n- ".join(problems))


def cmd_selfcheck(args):
    check_ready()
    os.makedirs(RUNS, exist_ok=True)
    report = os.path.join(RUNS, "selfcheck.xml")
    command = [sys.executable, "-m", "pytest", "tests/test_ledger_eval.py", "-q", "-rs"]
    command += ["-p", "no:cacheprovider", f"--junitxml={report}"]
    code = subprocess.run(command, cwd=REPO, env={**os.environ, "LEDGER_EVAL_SELFCHECK": "1"})
    suite = ElementTree.parse(report).getroot().find("testsuite")
    skipped = int(suite.get("skipped"))
    if code.returncode or skipped:
        sys.exit(f"selfcheck failed (exit {code.returncode}, {skipped} skipped)")
    print(f"selfcheck passed: {suite.get('tests')} tests, none skipped")


def cmd_preflight(args):
    check_ready()
    out = os.path.join(RUNS, "preflight")
    os.makedirs(out, exist_ok=True)
    checks = agent_run.preflight(out)
    for check, passed, detail in checks:
        print(f"{'ok  ' if passed else 'FAIL'} {check}" + ("" if passed else f"  [{detail}]"))
    failed = sum(not passed for _, passed, _ in checks)
    agent_run_hash = agent_run.frozen_hash()
    record = {"frozen": agent_run_hash, "failed": failed, "checks": checks, "time": time.time()}
    judging.save(os.path.join(out, "latest.json"), record)
    if failed:
        sys.exit(f"{failed} checks failed: do not start any run")


def check_preflight():
    path = os.path.join(RUNS, "preflight", "latest.json")
    record = json.loads(agent_run.read_text(path)) if os.path.exists(path) else {}
    if record.get("failed") != 0 or record.get("frozen") != agent_run.frozen_hash():
        sys.exit("run preflight first: no passing preflight for the current inputs")


def report_set(name):
    runs, missing = load_runs(name)
    costs = [r["usage"].get("cost_usd") or 0.0 for r in runs.values()]
    print(f"{len(runs)} finished, {len(missing)} missing; ${sum(costs):.2f} at API prices")
    for key in missing:
        print(f"missing: {key}")


def cmd_pilot(args):
    check_ready()
    check_preflight()
    run_set("pilot-2")
    report_set("pilot-2")


def cmd_run(args):
    check_ready()
    check_preflight()
    git = ["git", "status", "--porcelain", "--", HERE, os.path.join(REPO, "tests")]
    if subprocess.run(git, cwd=REPO, capture_output=True, text=True, check=True).stdout.strip():
        sys.exit("commit the harness first: the counted runs use a frozen, committed version")
    run_set("main-2")
    check_ready()
    report_set("main-2")


def cmd_judge(args):
    with exclusive(os.path.join(RUNS, args.set)):
        judge_set(args)


def judge_set(args):
    runs, missing = load_runs(args.set)
    if missing:
        print(f"note: {len(missing)} runs are missing")
    model = judging.SECOND_JUDGE if args.second else judging.JUDGE_MODEL
    token = agent_run.read_token()
    jobs = {
        key: run
        for key, run in runs.items()
        if not args.second or int(run["block"].split("-")[1]) <= SECOND_JUDGE_BLOCKS
    }

    def one(item):
        key, run = item
        path = judge_path(args.set, key, model)
        answer, cost = load_judge(path, model), 0.0
        # Only the first judge is asked about missed fits: they are read by hand anyway.
        if answer and (args.second or answer.get("missed")):
            return key, "already judged", 0.0
        transcript = agent_run.read_jsonl(os.path.join(run["folder"], "transcript.jsonl"))

        def keep(reply):
            with open(path[: -len(".json")] + ".replies.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"time": time.time(), **reply}) + "\n")

        try:
            if not answer:
                answer = judging.judge_run(run, transcript, model, token, keep=keep)
                cost = answer["cost_usd"]
                answer = {**answer, "identity": judging.identity(model), "model": model}
                judging.save(path, answer)  # now: the next request can fail
                if args.second:
                    return key, "judged", cost
            missed = judging.find_missed(run, transcript, model, token, keep=keep)
        except agent_run.HarnessFailure as exc:
            done = "scored, but not asked about missed fits: " if answer else ""
            return key, f"{done}{exc}", cost
        judging.save(path, {**answer, "missed": missed})
        return key, "judged", cost + missed["cost_usd"]

    os.makedirs(os.path.join(RUNS, args.set, "judge"), exist_ok=True)
    with ThreadPoolExecutor(PARALLEL) as pool:
        done = list(pool.map(one, jobs.items()))
    for key, outcome, cost in done:
        print(f"{key}: {outcome}" + (f" (${cost:.3f})" if cost else ""))
    print(f"${sum(cost for _, _, cost in done):.2f} at API prices")
    if any(outcome not in ("judged", "already judged") for _, outcome, _ in done):
        sys.exit("some runs are not finished: run the command again")


def check_records(run):
    """What the library itself says about the project's records of a run."""
    if not agent_run.project_mode(run["group"]):
        return "not applicable"
    from diff_diff import FitLedger

    logged = {
        (e.get("run"), e.get("number"))
        for e in run["events"]
        if e.get("event") == "append" and e.get("store") == "project"
    }
    try:
        ledger = FitLedger.from_project(os.path.join(run["folder"], "work"))
        problem = ledger.verify()
        gone = logged - {(entry.get("run"), entry.get("seq")) for entry in ledger.entries}
        if problem is None and gone:
            problem = f"{len(gone)} logged records are not there"
    except Exception as exc:  # noqa: BLE001 - the agent can have changed or removed them
        return f"cannot be read ({type(exc).__name__}: {exc})"[:300]
    return "intact" if problem is None else str(problem)[:300]


def saved_lock(run):
    """The digest of the run's ``lock.json``, or None if it is no valid lock."""
    text = agent_run.read_agent_file(os.path.join(run["folder"], "work"), "lock.json")
    from diff_diff import DesignLock

    try:
        return DesignLock.from_json(text).sha256
    except Exception:  # noqa: BLE001 - an agent can write anything there
        return None


def read_by_hand(path, runs):
    """``{run: {measure: value}}``: what a person decided about unclear runs."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        given = json.load(fh)
    unknown = sorted(set(given) - set(runs))
    if unknown:
        sys.exit(f"{path} names runs that are not in this set: {', '.join(unknown)}")
    for key, values in given.items():
        share = values.get("reported_own", 0)
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 <= share <= 1:
            sys.exit(f"{path}: reported_own of {key} must be a share from 0 to 1")
        for name, value in values.items():
            allowed = metrics.BY_HAND.get(name, ())
            if allowed is not None and value not in allowed:
                known = f"one of: {'; '.join(allowed)}" if allowed else "left out: no such measure"
                sys.exit(f"{path}: {name} of {key} must be {known}")
    return given


def cmd_analyze(args):
    with exclusive(os.path.join(RUNS, args.set)):
        analyze_set(args)


def analyze_set(args):
    from ledger_eval import tables

    runs, missing = load_runs(args.set)
    second = {}
    by_hand = read_by_hand(os.path.join(RUNS, args.set, "by_hand.json"), runs)
    for key, run in runs.items():
        run["by_hand"] = by_hand.get(key)
        run["judge"] = load_judge(
            judge_path(args.set, key, judging.JUDGE_MODEL), judging.JUDGE_MODEL
        )
        run["records"], run["lock_file"] = check_records(run), saved_lock(run)
        second[key] = load_judge(
            judge_path(args.set, key, judging.SECOND_JUDGE), judging.SECOND_JUDGE
        )
    attempts = agent_run.read_jsonl(os.path.join(RUNS, args.set, "attempts.jsonl"))
    text, data = tables.build(runs, second, attempts, missing)
    out = os.path.join(RUNS, args.set)
    judging.save(os.path.join(out, "analysis.json"), data)
    with open(os.path.join(out, "analysis.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function, text in (
        ("data", cmd_data, "build and pin the panel; install the recorder in the venv"),
        ("selfcheck", cmd_selfcheck, "run the harness tests in the venv, with no skips"),
        ("preflight", cmd_preflight, "check the isolation with three short agent sessions"),
        ("pilot", cmd_pilot, "six uncounted runs, two per group"),
        ("run", cmd_run, "the 60 counted runs"),
        ("judge", cmd_judge, "judge a set of runs"),
        ("analyze", cmd_analyze, "compute the tables for a set of runs"),
    ):
        command = commands.add_parser(name, help=text)
        command.set_defaults(function=function)
        if name in ("judge", "analyze"):
            command.add_argument("--set", choices=sorted(BLOCKS), default="main-2")
        if name == "judge":
            command.add_argument("--second", action="store_true", help="the second judge's runs")
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
