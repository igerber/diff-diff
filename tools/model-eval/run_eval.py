#!/usr/bin/env python3
"""Decides whether to switch the session model. See README.md for the order of the steps."""

import argparse
import collections
import json
import os
import random
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model_eval import (  # noqa: E402
    attempt,
    campaign,
    check_review,
    corpus,
    grade,
    preflight,
    rate,
    verdict,
)

RULE = os.path.join(HERE, "rule.json")


def frozen_problems():
    """The tasks and the context must be the frozen ones."""
    manifest = corpus.load(os.path.join(HERE, "manifest.json"))
    problems = []
    for name, key in (("corpus", "set_sha256"), ("context", "context_sha256")):
        if corpus.tree_hash(os.path.join(HERE, name)) != manifest.get(key):
            problems.append(f"{name}/ differs from the manifest")
    return problems


def committed(*names):
    """True when these files are committed and unchanged."""
    paths = [os.path.join(HERE, n) for n in names]
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *paths], capture_output=True, cwd=HERE
    )
    changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=HERE)
    return tracked.returncode == 0 and changed.returncode == 0


def outcomes(name, labels):
    """The graded attempts of these labels; stops when one is missing."""
    plan = corpus.load(os.path.join(campaign.folder_of(name), "plan.json"))
    plan = [p for p in plan if p["label"] in labels]
    # Reruns belong to a comparison only when both of its arms have them.
    both = {t for t in {p["task"] for p in plan}
            if {p["label"] for p in plan if p["round"] == 2 and p["task"] == t} == set(labels)}  # fmt: skip
    plan = {p["id"]: p for p in plan if p["round"] == 1 or p["task"] in both}
    # As recorded when the run began; ``check`` compares that with today.
    shared = corpus.load(os.path.join(campaign.folder_of(name), "run.json")).get("shared")
    versions = {t: grade.key_version(t) for t in {p["task"] for p in plan.values()}}
    grades = {
        i: g
        for i, g in grade.load(name).items()
        if i in plan and grade.current(g, versions, shared)
    }
    if len(grades) < len(plan):
        raise SystemExit(f"{len(plan) - len(grades)} attempts are not graded yet")
    return [{**plan[i], "gates": grade.gates(g)} for i, g in grades.items()]


def show_facts(name):
    folder = campaign.folder_of(name)
    facts = list(campaign.finished(folder).values())
    faults = collections.Counter(f["fault"] for f in campaign.faults(folder))
    print("ends:", dict(collections.Counter(f["end"] for f in facts)), "faults:", dict(faults))
    print("refused:", sum(f["refused"] for f in facts))
    if facts:
        seconds, costs = [f["seconds"] for f in facts], [
            f["cost_usd"] for f in facts if f["cost_usd"]
        ]
        print(
            f"minutes: median {statistics.median(seconds) / 60:.1f}, longest {max(seconds) / 60:.1f}"
        )
        if costs:
            print(
                f"API-price cost: mean ${statistics.mean(costs):.2f} over {len(costs)} attempts that report it"
            )


def noise(name):
    """What a calibration shows, and whether a campaign may start with the numbers in rule.json."""
    data, rule = outcomes(name, "XY"), corpus.load(RULE)
    counts, folder = grade.summary(name), campaign.folder_of(name)
    print(json.dumps(counts))
    rates = {}
    for task in sorted({o["task"] for o in data}):
        rates[task] = {}
        for gate in verdict.GATES:
            seen = [o["gates"][gate] for o in data if o["task"] == task and gate in o["gates"]]
            if seen:  # half a pass and half a fail added: four attempts never prove 0% or 100%
                rates[task][gate] = (sum(seen) + 0.5) / (len(seen) + 1)
    print(
        "excess between the halves:", {g: verdict.excess(data, "X", "Y", g) for g in verdict.GATES}
    )
    print("flagged:", verdict.flagged(data, "X", "Y"), verdict.flagged(data, "Y", "X"))
    shares = {}
    for title, drop, prefer in (
        ("equal", {}, 0.5),
        ("15 points worse on all gates", {g: 0.15 for g in verdict.GATES}, 0.5),
        ("25 points worse on all gates", {g: 0.25 for g in verdict.GATES}, 0.5),
        ("25 points worse on correctness", {"correctness": 0.25}, 0.5),
        ("25 points worse on rules", {"rules": 0.25}, 0.5),
        ("equal, ratings 75/25 for the current model", {}, 0.75),
    ):
        shares[title] = verdict.simulate(rates, drop, rule, prefer=prefer)
        print(f"{title}: {shares[title]}")
    title = "15 points worse on all gates, failing together"
    worse = {g: 0.15 for g in verdict.GATES}
    shares[title] = verdict.simulate(rates, worse, rule, together=True)
    print(f"{title}: {shares[title]}")
    all_faults = [f["fault"] for f in campaign.faults(folder)]
    faults = [f for f in all_faults if f not in (*campaign.STOPPING, campaign.VOID)]
    path = os.path.join(folder, "reviewed.json")  # attempts whose disputed checks Codex settled
    reviewed = set(corpus.load(path)) if os.path.exists(path) else set()
    disputed = {i for i, g in grade.load(name).items() if g["differed"] or g["doubts"]}
    unruled = check_review.unruled(name)
    launches = len(campaign.finished(folder)) + len(faults)
    tests = {
        "graders differ on at most 15%": counts["disagreement"] <= 0.15,
        "faults on at most 5%": len(faults) / launches <= 0.05,
        "no attempt could show the login token": "token in output" not in all_faults,
        f"disputed checks settled ({len(disputed - reviewed)} open)": disputed <= reviewed,
        f"checks that always failed ruled on ({len(unruled)} open)": not unruled,
        "changed checks installed": not check_review.waiting(name),
        "equal model: STAY at most 15%": shares["equal"]["STAY"] <= 0.15,
        "15 points worse: STAY at least 60%": shares["15 points worse on all gates"]["STAY"] >= 0.6,
        "the same with gates that fail together: STAY at least 60%": shares[title]["STAY"] >= 0.6,
    }
    for test, ok in tests.items():
        print("ok  " if ok else "FAIL", test)
    record = {"run": name, "passed": all(tests.values()), "tests": tests, "rule": rule,
              "simulated": shares, "grading": counts, **campaign.identity()}  # fmt: skip
    campaign.write(HERE, "calibration.json", record)


def preflight_problems():
    """The isolation check must have passed with the harness and the arms as they are now."""
    path = os.path.join(HERE, "preflight.json")
    record = corpus.load(path) if os.path.exists(path) else {}
    if not record.get("passed"):
        return ["preflight.json does not show a pass"]
    same = record["cli"] == attempt.CLI_VERSION and record.get("setup") == preflight.setup()
    return [] if same else ["the harness, the arms or Claude Code changed after `preflight`"]


def may_start():
    """Why a campaign may not start yet, or an empty list."""
    problems, now = [*frozen_problems(), *preflight_problems()], campaign.identity()
    path = os.path.join(HERE, "calibration.json")
    record = corpus.load(path) if os.path.exists(path) else {}
    if not record.get("passed"):
        problems.append("calibration.json does not show a pass")
    elif {k: record.get(k) for k in now} != now or record["rule"] != corpus.load(RULE):
        problems.append("Claude Code, the harness, the tasks or the rule changed after `noise`")
    if corpus.load(RULE)["status"] != "final":
        problems.append("rule.json is not final")
    if not committed("rule.json", "DECISION_RULE.md", "manifest.json", "calibration.json"):
        problems.append("the rule and the calibration record are not committed")
    return problems


def add_reruns(name, tasks, labels, count):
    """More attempts for these two arms on each flagged task, unless they are planned already."""
    folder = campaign.folder_of(name)
    plan = corpus.load(os.path.join(folder, "plan.json"))
    planned = {(p["task"], p["label"]) for p in plan if p["round"] == 2}
    before = len(plan)
    for task in tasks:
        new = [x for x in labels if (task, x) not in planned]
        plan += campaign.ordered([task], new, range(count), random.SystemRandom(), number=2)
    campaign.write(folder, "plan.json", plan)
    return len(plan) - before


def final(name):
    folder, record = campaign.folder_of(name), campaign.check(name, "campaign", reading=True)
    rule = record["rule"]
    if not (record.get("shared") and record.get("harness")):
        print("WARNING: this run did not record its harness and grading versions; not verified.")
    labels = corpus.load(os.path.join(folder, "sealed", "arms.json"))["labels"]
    label = {arm: x for x, arm in labels.items()}
    base, high, medium = (label[a] for a in ("current", "candidate", "candidate-medium"))
    ratings, agreed = rate.results(name)

    def rerun(result, other):
        added = add_reruns(name, result["rerun"], [base, other], rule["reruns"])
        print(f"RERUN: {added} attempts added. Run and grade again, then ask for the verdict.")

    answer, why = verdict.decide(outcomes(name, [base, high]), ratings, base, high, rule)
    if answer == "RERUN":
        return rerun(why, high)
    print(f"Model: {answer}\n{json.dumps(why, indent=1)}")
    print(f"repeated pairs rated the same: {agreed} of {rate.REPEATED}")
    if answer == "SWITCH":  # only now does the medium arm matter
        why = verdict.gate_results(outcomes(name, [base, medium]), base, medium, rule)
        if why["rerun"] and not why["regressed"]:
            return rerun(why, medium)
        print(
            f"Default effort: {'high' if why['regressed'] else 'medium'}\n{json.dumps(why, indent=1)}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=[
            "preflight",
            "calibrate",
            "run",
            "status",
            "grade",
            "checks",
            "accept",
            "noise",
            "draw",
            "rate",
            "verdict",
        ],
    )
    parser.add_argument("name", nargs="?", help="name of the run, such as opus-5-6")
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--limit", type=int, help="run only this many attempts for now")
    parser.add_argument(
        "--round", type=int, default=1, choices=(1, 2), help="of `checks` and `accept`"
    )
    args = parser.parse_args()
    if args.step == "preflight":
        checks = preflight.run()
        for check, ok, detail in checks:
            print("ok  " if ok else "FAIL", check, "" if ok else f"- {detail}")
        passed = all(ok for _, ok, _ in checks)
        campaign.write(HERE, "preflight.json", {
            "passed": passed, "cli": attempt.CLI_VERSION, "setup": preflight.setup(), "checks": {c: ok for c, ok, _ in checks},
        })  # fmt: skip
        raise SystemExit(0 if passed else 1)
    if not args.name:
        parser.error("this step needs the name of the run")
    folder = campaign.folder_of(args.name)
    started = os.path.exists(os.path.join(folder, "plan.json"))
    if args.step in ("calibrate", "run"):
        mode = "calibrate" if args.step == "calibrate" else "campaign"
        if not started:
            if problems := (may_start() if mode == "campaign" else frozen_problems()):
                raise SystemExit("; ".join(problems))
            arms = ["current", "current"] if mode == "calibrate" else list(campaign.ARMS)
            plan = campaign.create(args.name, mode, arms, corpus.load(RULE))
            print(f"{len(plan)} attempts planned")
        campaign.check(args.name, mode)
        if problems := preflight_problems():  # also when a run goes on
            raise SystemExit("; ".join(problems))
        print(
            campaign.execute(
                args.name, args.parallel, args.limit, lambda text: print(text, flush=True)
            )
        )
        show_facts(args.name)
    elif args.step == "status":
        show_facts(args.name)
    elif args.step == "grade":
        if campaign.check(args.name)["mode"] == "campaign":
            rate.results(args.name)  # stops here until every pair is rated
        print(
            json.dumps(
                grade.execute(args.name, args.parallel, lambda text: print(text, flush=True))
            )
        )
    elif args.step == "checks":
        campaign.check(args.name, "calibrate")
        say = lambda text: print(text, flush=True)  # noqa: E731
        print(check_review.execute(args.name, args.parallel, say, args.round))
    elif args.step == "accept":
        check_review.recover(args.name, args.round)
        campaign.check(args.name, "calibrate")
        print("changed tasks:", check_review.accept(args.name, args.round))
    elif args.step == "noise":
        campaign.check(args.name, "calibrate")
        noise(args.name)
    elif args.step == "draw":
        campaign.check(args.name, "campaign")
        labels = corpus.load(os.path.join(folder, "sealed", "arms.json"))["labels"]
        label = {arm: x for x, arm in labels.items()}
        print(rate.draw(args.name, label["current"], label["candidate"]), "pairs drawn")
    elif args.step == "rate":
        rate.serve(args.name)
    else:
        final(args.name)


if __name__ == "__main__":
    main()
