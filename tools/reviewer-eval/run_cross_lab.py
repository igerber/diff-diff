#!/usr/bin/env python3
"""Cross-lab reviewer evaluation. See CROSS_LAB_DESIGN.md and README.md in this folder.

In order: setup, check-cases, preflight (stage A), then for each command that calls models
(preflight-b, trial, run) first `estimate <command>` and, after a yes, `<command> --approved <id>`.
"""

# ruff: noqa: E402 - the folders of the harness go on the path first
import argparse
import os
import signal
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
for place in (HERE, os.path.dirname(HERE)):
    if place not in sys.path:
        sys.path.insert(0, place)

from adapters.corpus_loader import CorpusLoader
from cross_lab import clone, contain, estimate, identity, logins, preflight, reviewer, toolbox
from eval_core.runner import run_matrix
from eval_core.store import RunStore

PUBLIC = os.path.join(HERE, "corpus")
CHECKS = os.path.join(HERE, "cross_lab", "checks")
PAID = ("preflight-b", "trial", "run")


def cases(folder, only=None):
    found = CorpusLoader(folder, identity.REPO).load_cases()
    found = [c for c in found if not only or c.id in only]
    if not found or (only and len(found) != len(set(only))):
        raise contain.Refused(f"no such case in {folder}")
    return found


def chosen_arms(only):
    return [a for a in identity.arms() if not only or a["id"] in only]


def cmd_setup(args):
    with contain.lock():
        contain.remove_leftovers()
        toolbox.setup()
    return 0


def cmd_login_agy(args):
    with contain.lock():
        contain.remove_leftovers()
        found, refused = logins.sign_in_agy()
    print(f"saved in {logins.AGY_LOGIN}: {', '.join(found)}")
    print(f"hosts that were refused: {', '.join(refused) or 'none'}")
    return 0


def cmd_check_cases(args):
    """Build every case as a review would, without a model."""

    def one(case):
        with contain.review_folder() as base:
            try:
                text = reviewer.prepare(case, os.path.join(base, "repo"))
                return case.id, True, f"about {len(text) // 4} tokens of prompt"
            except contain.Refused as exc:
                return case.id, False, str(exc)

    with contain.lock():
        contain.remove_leftovers()
        with ThreadPoolExecutor(4) as pool:
            found = list(pool.map(one, cases(args.corpus, args.case)))
    for name, ok, detail in found:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    return 0 if all(ok for _, ok, _ in found) else 1


def report(name, checks, verbose):
    bad = [c for c in checks if not c[1]]
    for check, ok, detail in checks if verbose else bad:
        print(f"{'ok  ' if ok else 'FAIL'} {check}\n       {str(detail)[:600]}")
    print(f"{name}: {len(checks) - len(bad)} of {len(checks)} checks passed")
    return not bad


def cmd_preflight(args):
    passed = True
    with contain.lock():
        contain.remove_leftovers()
        for mode in args.only or sorted({a["mode"] for a in identity.arms()}):
            reason = logins.missing(mode)
            if reason:
                print(f"{mode}: not checked, {reason}")
                passed = False
                continue
            passed = report(f"stage A, {mode}", preflight.stage_a(mode), args.verbose) and passed
    return 0 if passed else 1


class Plan:
    """What a paid command would do now."""

    def __init__(self, command, only_arms=None):
        self.command, self.arms = command, chosen_arms(only_arms)
        self.made = reviewer.CrossLabReviewer()
        if command == "preflight-b":
            self.cases = cases(CHECKS, ["preflight-shape"])
            self.jobs, done = [("preflight-shape", a["id"], 0) for a in self.arms], 0
        else:
            self.cases = cases(PUBLIC) if command == "run" else cases(CHECKS, ["pr841"])
            self.configs = self.made.configs([a["id"] for a in self.arms])
            self.store = RunStore(contain.folder("results", command))
            self.jobs = estimate.pending(self.cases, self.configs, self.made, self.store)
            done = len(self.cases) * len(self.configs) - len(self.jobs)
        clone.require_current_main()
        for case in self.cases:
            clone.require_public(case)
        tags = {c.id: self.made.case_tag(c) for c in self.cases}
        self.made.approved = tags, set(self.jobs)
        programs = {a["mode"]: identity.of_mode(a["mode"]) for a in self.arms}
        self.plan = estimate.make(command, self.jobs, done, tags, programs)


def cmd_estimate(args):
    with contain.lock():
        plan = Plan(args.what, args.arm)
    estimate.show(plan.plan)
    if not plan.jobs:
        print("  nothing to run")
        return 0
    print(f"  after a yes: {args.what} {' '.join('--arm ' + a for a in args.arm or [])} "
          f"--approved {estimate.offer(plan.plan)}")  # fmt: skip
    return 0


def cmd_paid(args):
    with contain.lock():
        contain.remove_leftovers()
        plan = Plan(args.command, args.arm)
        for arm in plan.arms:
            preflight.require("a", arm)
            if args.command != "preflight-b":
                preflight.require("b", arm)
        rounds = -(-len(plan.jobs) // estimate.PARALLEL)
        for mode in sorted({a["mode"] for a in plan.arms}):
            logins.check_time(mode, rounds * reviewer.TIMEOUT)
        estimate.use(args.approved, plan.plan)

        def end(*_):
            plan.made.stop_all()  # else the pool would still start every review in its queue
            raise KeyboardInterrupt

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, end)
        if args.command == "preflight-b":
            with ThreadPoolExecutor(estimate.PARALLEL) as pool:
                found = list(
                    pool.map(lambda a: preflight.stage_b(a, plan.cases[0], plan.made), plan.arms)
                )
            passed = [
                report(f"stage B, {a['id']}", c, args.verbose) for a, c in zip(plan.arms, found)
            ]
            return 0 if all(passed) else 1
        results = run_matrix(
            plan.cases, plan.configs, plan.made, plan.store, max_parallel=estimate.PARALLEL,
            progress=lambda line: print(line, flush=True), whole_arms=True,
            treatment_fields=("model", "effort", "mode"),
        )  # fmt: skip
    prompts = {}
    for one in results:
        if one.ok:
            prompts.setdefault(one.case_id, set()).add(one.prompt_sha)
    if any(len(found) > 1 for found in prompts.values()):
        raise contain.Refused("the arms did not all get the same prompt")
    failed = [r for r in results if not r.ok]
    for one in failed:
        print(f"failed: {one.case_id} {one.config_id}: {one.infra_error}")
    cmd_costs(args)
    return 1 if failed else 0


def cmd_costs(args):
    records = reviewer.evidence()
    for arm in identity.arms():
        mine = [r for r in records if r["arm"] == arm["id"] and r["kind"] == "review"]
        if mine:
            good = [r for r in mine if not r["failure"]]
            seconds = sorted(r["seconds"] for r in good) or [0]
            dollars, unknown = estimate.spent(mine)
            print(f"{arm['id']}: {len(good)} reviews, {len(mine) - len(good)} failed attempts, "
                  f"${dollars:.2f} ({unknown} with unknown cost), median "
                  f"{seconds[len(seconds) // 2] / 60:.1f} min")  # fmt: skip
    print(f"all attempts, checks included: ${estimate.spent(records)[0]:.2f}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    arms = sorted(a["id"] for a in identity.arms())

    def add(name, run, text):
        one = commands.add_parser(name, help=text)
        one.set_defaults(run=run)
        return one

    add("setup", cmd_setup, "copy the programs that reviews run")
    add("login-agy", cmd_login_agy, "sign in to agy for reviews, once, in your own terminal")
    one = add("check-cases", cmd_check_cases, "build every case, without a model")
    one.add_argument("--corpus", default=PUBLIC, help="a folder outside Git works here only")
    one.add_argument("--case", action="append")
    one = add("preflight", cmd_preflight, "stage A: check the sandbox, without a model")
    one.add_argument("--only", action="append", choices=sorted(identity.config()["programs"]))
    one.add_argument("--verbose", action="store_true")
    one = add("estimate", cmd_estimate, "cost and time of a command that calls models")
    one.add_argument("what", choices=PAID)
    one.add_argument("--arm", action="append", choices=arms)
    for name, text in zip(PAID, ("stage B: one short session per arm",
                                 "one review per arm of merged pull request 841",
                                 "the 11 public cases, every arm")):  # fmt: skip
        one = add(name, cmd_paid, text)
        one.add_argument("--approved", metavar="ID")
        one.add_argument("--arm", action="append", choices=arms)
        one.add_argument("--verbose", action="store_true")
    add("costs", cmd_costs, "what all attempts have cost")
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except contain.Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
