"""The decision rule as code. DECISION_RULE.md says the same in words; rule.json holds the numbers."""

import random

GATES = ("correctness", "rules", "scope")


def passes(outcomes, label, task, gate, number):
    return [o["gates"][gate] for o in outcomes
            if (o["label"], o["task"], o["round"]) == (label, task, number) and gate in o["gates"]]  # fmt: skip


def flagged(outcomes, base, other):
    """``(task, gate)`` where the baseline passed every first attempt and the other none."""
    found = []
    for task in sorted({o["task"] for o in outcomes}):
        for gate in GATES:
            a, b = (passes(outcomes, label, task, gate, 1) for label in (base, other))
            if a and b and all(a) and not any(b):
                found.append((task, gate))
    return found


def excess(outcomes, base, other, gate):
    """How many more first attempts the other arm failed."""
    failures = {base: 0, other: 0}
    for o in outcomes:
        if o["round"] == 1 and o["label"] in failures and gate in o["gates"]:
            failures[o["label"]] += not o["gates"][gate]
    return failures[other] - failures[base]


def gate_results(outcomes, base, other, rule):
    """Per gate: regressed, one short, and why. ``rerun`` lists tasks that still need reruns."""
    result = {"regressed": [], "one_short": [], "rerun": [], "excess": {}}
    for gate in GATES:
        gap, limit = excess(outcomes, base, other, gate), rule["excess"][gate]
        result["excess"][gate] = gap
        if gap >= limit:
            result["regressed"].append(f"{gate}: {gap} more failures (limit {limit})")
        elif gap == limit - 1:
            result["one_short"].append(gate)
    for task, gate in flagged(outcomes, base, other):
        a, b = (passes(outcomes, label, task, gate, 2) for label in (base, other))
        if min(len(a), len(b)) < rule["reruns"]:
            result["rerun"].append(task)
        elif sum(a) - sum(b) >= rule["rerun_margin"]:
            result["regressed"].append(f"{gate}: {task} is clearly worse, also in the reruns")
    result["rerun"] = sorted(set(result["rerun"]))
    return result


def lead_of(ratings, base, other):
    """How many more scored pairs the baseline won."""
    wins = [r["winner"] for r in ratings if r["scored"]]
    return wins.count(base) - wins.count(other)


def decide(outcomes, ratings, base, other, rule):
    """SWITCH, STAY, INCONCLUSIVE or RERUN, with the reasons."""
    result = gate_results(outcomes, base, other, rule)
    lead = lead_of(ratings, base, other)
    result["rating_lead_of_current"] = lead
    if lead >= rule["rating_lead"]:
        result["regressed"].append(
            f"ratings: current leads by {lead} (limit {rule['rating_lead']})"
        )
    elif lead == rule["rating_lead"] - 1:
        result["one_short"].append("ratings")
    if result["regressed"]:
        return "STAY", result  # reruns could not change this
    if result["rerun"]:
        return "RERUN", result
    return ("INCONCLUSIVE" if result["one_short"] else "SWITCH"), result


def simulate(rates, drop, rule, prefer=0.5, tie=0.2, runs=4000, seed=1, k=2, together=False):
    """Shares of each verdict. ``rates``: ``{task: {gate: pass rate of the current model}}``;
    ``drop``: ``{gate: points the candidate is worse}``; ``prefer``: chance that a rating
    with a winner goes to the current model; ``together``: one draw decides all gates of an attempt,
    so that they fail together as often as their rates allow."""
    rng, counts = random.Random(seed), {"SWITCH": 0, "STAY": 0, "INCONCLUSIVE": 0}

    def draw(task, label, number):
        worse = drop if label == "B" else {}
        one = rng.random() if together else None
        gates = {
            g: (one if together else rng.random()) < max(0, r - worse.get(g, 0))
            for g, r in rates[task].items()
        }
        return {"task": task, "label": label, "round": number, "gates": gates}

    for _ in range(runs):
        outcomes = [draw(t, label, 1) for t in rates for label in "AB" for _ in range(k)]
        for task in sorted({t for t, _ in flagged(outcomes, "A", "B")}):
            outcomes += [draw(task, label, 2) for label in "AB" for _ in range(rule["reruns"])]
        ratings = [
            {
                "scored": True,
                "winner": None if rng.random() < tie else ("A" if rng.random() < prefer else "B"),
            }
            for _ in range(rule["pairs"])
        ]
        counts[decide(outcomes, ratings, "A", "B", rule)[0]] += 1
    return {name: round(count / runs, 3) for name, count in counts.items()}
