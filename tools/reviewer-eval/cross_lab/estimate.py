"""What a command would cost, shown before it runs, and the approval of exactly that."""

import json
import math
import os
import re
import secrets

from eval_core.store import run_key

from cross_lab import contain, identity, reviewer, toolbox, usage

PARALLEL = 4
MINUTES = (4, 12)  # per review: the average of the last campaign, and three times that
SHORT = (0.2, 0.8)  # dollars for one short session; a guess until one has been measured
SHORT_MINUTES = (2, 10)


def pending(cases, configs, made, store, repeats=1):
    """The reviews that ``run_matrix`` would start now: ``[(case id, arm id, repeat)]``."""
    left = []
    arm_tags = {c.id: made.experiment_tag(c) for c in configs}
    for case in cases:
        case_tag = made.case_tag(case)
        for config in configs:
            for repeat in range(repeats):
                key = run_key(case.id, config.id, repeat, arm_tags[config.id], case_tag)
                saved = store.load(key)
                if not (saved and saved.ok and saved.prompt_sha == made.prompt_sha_for(case)):
                    left.append((case.id, config.id, repeat))
    return left


def per_job(arm, short, records):
    """``(low, high, where from)`` in dollars for one job of this arm."""
    kind = "stage-b" if short else "review"
    known = [r["cost_usd"] for r in records if r["arm"] == arm["id"] and r["kind"] == kind
             and r["model"] == arm["model"] and r["cost_usd"] and not r["failure"]]  # fmt: skip
    if known:
        return sum(known) / len(known), max(known), f"measured on {len(known)}"
    if short:
        return (*SHORT, "a guess")
    return (*usage.planned(arm["model"]), "planned in the design, section 8")


def minutes(jobs, short, records):
    """``[low, high]`` for all jobs, ``PARALLEL`` at a time. Measured times count where there are any."""
    kind, low, high, first, slowest = "stage-b" if short else "review", 0.0, 0.0, 0.0, 0.0
    for _, arm, _ in jobs:
        known = [r["seconds"] / 60 for r in records if r["arm"] == arm and r["kind"] == kind
                 and r.get("seconds") and not r["failure"]]  # fmt: skip
        guess = SHORT_MINUTES if short else MINUTES
        few, many = (sum(known) / len(known), max(known)) if known else guess
        low, high = low + few, high + many
        first, slowest = max(first, few), max(slowest, many)
    # At worst, the longest one starts when the others are nearly done.
    longest = slowest if len(jobs) > PARALLEL else 0.0
    least, most = max(low / PARALLEL, first), max(high / PARALLEL + longest, slowest)
    return [math.ceil(least), math.ceil(most)]


def spent(records=None):
    """``(dollars, how many attempts have no known cost)``; those count at the high figure."""
    records = reviewer.evidence() if records is None else records
    arms = {a["id"]: a for a in identity.arms()}
    dollars, unknown = 0.0, 0
    for one in records:
        if one["cost_usd"] is None:
            unknown += 1
            if one["arm"] in arms:
                dollars += per_job(arms[one["arm"]], one["kind"] != "review", records)[1]
        else:
            dollars += one["cost_usd"]
    return dollars, unknown


def make(command, jobs, done=0, cases=None, programs=None):
    """Everything that the approval covers.

    ``cases`` and ``programs`` are the hashes of what would be sent and of what would run.
    """
    arms = {a["id"]: a for a in identity.arms()}
    short, records = command == "preflight-b", reviewer.evidence()
    rows = []
    for name, arm in arms.items():
        count = sum(job[1] == name for job in jobs)
        if count:
            low, high, source = per_job(arm, short, records)
            rows.append({"arm": name, "model": arm["model"], "effort": arm["effort"], "jobs": count,
                         "low": round(count * low, 2), "high": round(count * high, 2),
                         "source": source})  # fmt: skip
    return {
        "command": command,
        "jobs": [list(j) for j in jobs],
        "done": done,
        "cases": cases,
        "programs": programs,
        "rows": rows,
        "minutes": minutes(jobs, short, records),
        "harness": identity.harness_sha(),
        "prices": toolbox.sha(os.path.join(identity.HERE, "prices.json")),
        "arms": identity.arms(),
    }


def show(plan, say=print):
    say(f"{plan['command']}: {len(plan['jobs'])} sessions to run, {plan['done']} already done")
    for r in plan["rows"]:
        say(f"  {r['arm']:8} {r['model']} {r['effort']}: {r['jobs']} x, "
            f"${r['low']:.2f} to ${r['high']:.2f} ({r['source']})")  # fmt: skip
    low, high = (sum(r[k] for r in plan["rows"]) for k in ("low", "high"))
    say(f"  total ${low:.2f} to ${high:.2f} at API prices; on a subscription this is allowance")
    say(f"  about {plan['minutes'][0]} to {plan['minutes'][1]} minutes, {PARALLEL} at a time")
    dollars, unknown = spent()
    say(f"  all attempts so far: ${dollars:.2f}, {unknown} of them without a known cost")


def _path(name):
    return os.path.join(contain.folder("results", "estimates"), name)


def offer(plan):
    """Save the plan under a new id, which the maintainer's yes refers to."""
    name = secrets.token_hex(4)
    with open(_path(f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(plan, fh, indent=1)
    return name


def use(name, plan):
    """Accept an id once, and only if it was made for exactly this plan."""
    if not name:
        raise contain.Refused("this calls models; run `estimate` and pass --approved <id>")
    if not re.fullmatch(r"[0-9a-f]{8}", name) or not os.path.exists(_path(f"{name}.json")):
        raise contain.Refused(f"there is no open estimate {name}")
    with open(_path(f"{name}.json"), encoding="utf-8") as fh:
        offered = json.load(fh)
    if offered != json.loads(json.dumps(plan)):
        raise contain.Refused("what would run differs from the approved estimate; make a new one")
    os.rename(_path(f"{name}.json"), _path(f"{name}.used"))
