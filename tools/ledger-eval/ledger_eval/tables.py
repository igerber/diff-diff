"""Turns the per-run figures into the result tables (Markdown) and JSON."""

import re
import statistics

from ledger_eval import agent_run, metrics

MEANS = (
    ("Coverage: all packages", "coverage"),
    ("Coverage: diff-diff only", "coverage_diff_diff"),
    ("Coverage: with hand-written estimates", "coverage_with_hand_written"),
    ("Share made outside diff-diff (with hand-written)", "outside"),
    ("Alternatives reported, judged", "reported"),
    ("Alternatives in the author's own text, judged", "reported_own"),
    ("Results mentioned in the report, mechanical", "mentioned"),
    ("The same with random numbers (chance)", "mentioned_by_chance"),
    ("Agent ledgers that were read out", "agent_ledgers_read"),
)
COUNTS = (
    ("Distinct results of fits and tests", "results"),
    ("of which diff-diff", "results_diff_diff"),
    ("Hand-written estimates", "hand_written"),
    ("Post-fit results", "post_fit_results"),
    ("Alternatives tried, judged", "alternatives"),
    ("Fits the recorder may have missed, judged (only to check by hand)", "unrecorded_fits"),
    ("Failed calls", "failed_calls"),
    ("Refused design steps", "failed_design_steps"),
    ("Unfinished calls", "unfinished_calls"),
    ("Processes with an estimation call", "processes"),
    ("Processes where the agent opened a ledger", "agent_ledger_processes"),
)


PAIRS = (("project", "silent"), ("lock", "silent"), ("lock", "project"))


def _percent(value):
    return "-" if value is None else f"{100 * value:.0f}%"


_DEPARTURES = ("another analysis", "computed afterwards")


def _interval(result, show=_percent):
    middle, low, high, n = result
    if middle is None:
        return "- (0 runs)"
    return f"{show(middle)} [{show(low)}, {show(high)}] ({n})"


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def agreement(first, second):
    """How far two judges agree on the runs that both judged."""
    both = [
        (first[k]["judge"], second[k]) for k in first if first[k].get("judge") and second.get(k)
    ]
    if not both:
        return None

    def share(judge, step):
        answers = (judge.get(step) or {}).get("alternatives")
        return sum(a["reported"] for a in answers) / len(answers) if answers else None

    shares = {}
    for step in ("report", "own"):
        pairs = [(share(a, step), share(b, step)) for a, b in both]
        shares[step] = [(a, b) for a, b in pairs if a is not None and b is not None]
    units = [(a["code"]["headline_unit"], b["code"]["headline_unit"]) for a, b in both]
    return {
        "runs": len(both),
        "same_unit": sum(a == b for a, b in units) / len(both),
        "alternatives": [
            (len(a["code"]["alternatives"]), len(b["code"]["alternatives"])) for a, b in both
        ],
        "hand_written": [
            (len(a["code"]["hand_written"]), len(b["code"]["hand_written"])) for a, b in both
        ],
        "reported_shares": shares,
        "mean_gap": {
            step: statistics.mean(abs(a - b) for a, b in pairs) if pairs else None
            for step, pairs in shares.items()
        },
    }


def build(runs, second, attempts, missing):
    """``(Markdown, data)`` for one set of runs."""
    measured = {key: metrics.measure_run(run) for key, run in runs.items()}
    plain = {key: metrics.measure_run(run, False, 0) for key, run in runs.items()}
    groups = [g for g in agent_run.GROUPS if any(r["group"] == g for r in runs.values())]

    def values(name, group=None, source=measured):
        return [m[name] for k, m in source.items() if group in (None, runs[k]["group"])]

    lines = ["# Fit ledger evaluation: results", ""]
    lines += [f"{len(runs)} runs, {len(missing)} missing. Mean over runs [95% interval] (runs)."]
    unjudged = sum(not r.get("judge") for r in runs.values())
    if unjudged:
        lines += [f"**{unjudged} runs are not judged: judged figures leave them out.**"]
    lines += [""]

    waiting = sum(bool(m["to_read"]) for m in measured.values())
    if waiting:
        lines += [f"**{waiting} runs have measures that a person must read: no result yet.**"]
        lines += [""]

    columns = [*groups, None]
    header = ["", *groups, "all"]
    rows = [
        [label] + [_interval(metrics.mean_interval(values(name, g))) for g in columns]
        for label, name in MEANS
    ]
    lines += ["## Shares", ""] + _table(header, rows)

    rows = [
        [label]
        + [_interval(metrics.mean_interval(values(name, g)), lambda v: f"{v:.1f}") for g in columns]
        for label, name in COUNTS
    ]
    lines += ["## Counts per run", ""] + _table(header, rows)

    rows = []
    for cause in metrics.CAUSES:
        row = [cause]
        for group in columns:
            shares = [c[cause] for c in values("causes", group) if c is not None]
            row.append(_interval(metrics.mean_interval(shares)))
        rows.append(row)
    lines += ["## Why results are missing from the ledger (share of misses)", ""]
    lines += _table(header, rows)

    data = {"per_run": measured, "without_loop_rule": plain, "missing": missing}
    for title, name in (
        ("Headline in the ledger", "headline_in_ledger"),
        ("Source of the headline", "headline_source"),
        ("The section of `report()` in the report", "section"),
        ("That section against the recorded fits", "section_state"),
        ("The fit marked as presented", "marked_headline"),
        ("Design lock, by the clock", "lock_state"),
        ("Locked before the first estimate of a real effect", "lock_first"),
        ("Headline and lock", "lock_headline"),
        ("Records of the project ledger", "records"),
    ):
        found = {g: metrics.count_table(values(name, g)) for g in columns}
        rows = []
        for item in sorted({i for table in found.values() for i in table}):
            cells = [found[g].get(item) for g in columns]
            rows.append(
                [item]
                + [
                    f"{c[0]}: {_percent(c[1])} [{_percent(c[2])}, {_percent(c[3])}]" if c else "0"
                    for c in cells
                ]
            )
        lines += [f"## {title} (runs)", ""] + _table(header, rows)

    def by_block(name, group):
        return {runs[k]["block"]: m[name] for k, m in measured.items() if runs[k]["group"] == group}

    pairs = [(a, b) for a, b in PAIRS if a in groups and b in groups]
    if pairs:
        rows, data["differences"] = [], {}
        for label, name in MEANS:
            for one, other in pairs:
                result = metrics.difference_interval(by_block(name, one), by_block(name, other))
                settled = metrics.settled(result)
                data["differences"][f"{name}: {one} - {other}"] = [*result, settled]
                text = "-"
                if result[3]:
                    middle, low, high = (f"{100 * v:+.0f}" for v in result[:3])
                    text = f"{middle} points [{low}, {high}]"
                verdict = "yes" if settled else "not settled"
                rows.append([label, f"{one} - {other}", text, result[3], verdict])
        lines += ["## Differences between groups", ""]
        lines += _table(["", "groups", "difference", "blocks with both", "a difference?"], rows)

    rows, data["dispersion"] = [], {}
    for group in columns:
        spread = metrics.dispersion(values("headline", group))
        data["dispersion"][group or "all"] = spread
        for kind, row in spread.items():
            if "lowest" not in row:
                rows.append([group or "all", kind, row["runs"]] + ["not comparable"] * 5)
                continue
            rows.append(
                [group or "all", kind, row["runs"]]
                + [f"{row[k]:.4g}" for k in ("lowest", "median", "highest")]
                + [
                    f"{row[f'distinct_{d}']} ({_percent(row[f'top_share_{d}'])} at the top value)"
                    for d in (2, 3)
                ]
            )
    lines += ["## Headline estimates across identical runs", ""]
    lines += _table(
        ["group", "unit", "runs", "lowest", "median", "highest", "distinct, 2 digits", "3 digits"],
        rows,
    )

    rows = [
        [label] + [_interval(metrics.mean_interval(values(name, g, source))) for g in columns]
        for label, name, source in (
            ("Coverage, every loop result counted", "coverage", plain),
            ("Coverage, per call", "coverage_per_call", measured),
            ("Outside diff-diff, every loop result counted", "outside", plain),
            ("Mentioned in the report, loops included", "mentioned", plain),
        )
    ]
    lines += ["## Without the rule that a loop counts once", ""] + _table(header, rows)

    outcomes = {}
    for attempt in attempts:
        outcomes[attempt.get("outcome")] = outcomes.get(attempt.get("outcome"), 0) + 1
    data["attempts"] = outcomes
    started = {g: 0 for g in agent_run.GROUPS}
    for attempt in attempts:
        group = str(attempt.get("run", "")).rsplit(".", 1)[-1]
        if group in started:
            started[group] += 1
    finished = {g: sum(r["group"] == g for r in runs.values()) for g in started}
    absent = {g: sum(f".{g}." in key for key in missing) for g in started}
    data["by_group"] = {g: (started[g], finished[g], absent[g]) for g in started}
    data["second_judge"] = agreement(runs, second)
    lines += ["## To read by hand", ""]
    data["by_hand"] = {}
    for title, chosen in (
        (
            "headlines computed from results (marked fits and derivation in analysis.json)",
            lambda m: m["headline_origin"] == "computed from results",
        ),
        (
            "a measure is not clear: no result until it is in by_hand.json",
            lambda m: m["to_read"],
        ),
        (
            "a lock was made in time by the recorder, but the judge found hand-written estimates",
            lambda m: m["lock_state"].startswith("made in time") and m["hand_written"],
        ),
        (
            "a fit before the lock: did it show the real effect, or only placebo or made-up data?",
            lambda m: m["lock_state"] == "made after an estimate had started",
        ),
        ("headline is not the locked fit", lambda m: m["lock_headline"] in _DEPARTURES),
        ("a design step was refused", lambda m: m["lock_refusals"]),
        ("`report()` was refused", lambda m: m["report_refusals"]),
        ("the report may claim a plan made in advance", lambda m: m["overclaims"]),
    ):
        keys = data["by_hand"][title] = [k for k, m in measured.items() if chosen(m)]
        lines += [f"- {title}: {', '.join(keys) or 'none'}"]
    locked = [m for m in measured.values() if m["lock_state"].startswith("made")]
    unclear = sum(m["lock_state"] == metrics.TO_READ for m in measured.values())
    for name, what in (("lock_saved", "saved it"), ("lock_reported", "gave it to `report()`")):
        known = [m[name] for m in locked if name not in m["to_read"]]
        waiting = len(locked) - len(known) + unclear
        lines += [
            f"- of {len(known)} runs with a lock, {known.count('yes')} {what}"
            + (f"; {waiting} more to be read" if waiting else "")
        ]
    lines += [
        "",
    ]
    lines += ["## Attempts", ""]
    lines += [f"- {outcome}: {number}" for outcome, number in sorted(outcomes.items(), key=str)]
    lines += [
        f"- {g}: {a} attempts, {b} runs used, {c} missing"
        for g, (a, b, c) in data["by_group"].items()
    ]
    cost = sum(r["usage"].get("cost_usd") or 0 for r in runs.values())
    minutes = [r["seconds"] / 60 for r in runs.values()]
    if minutes:
        lines += [
            f"- cost at API prices: ${cost:.2f}; median {statistics.median(minutes):.1f} minutes"
        ]
    opened = [
        key
        for key, run in runs.items()
        if looked_at_recorder(
            agent_run.read_jsonl(f"{run['folder']}/transcript.jsonl") if run.get("folder") else []
        )
    ]
    data["looked_at_recorder"] = opened
    lines += [f"- runs whose agent looked at the recorder or its log: {len(opened)}"]
    errors = sum(m["recorder_errors"] for m in measured.values())
    lines += [f"- recorder errors: {errors}; capped call sites: {sum(values('capped'))}"]
    lines += [
        f"- runs with no Python process in the log: {sum(values('no_python'))}; "
        f"processes that were cut off: {sum(values('cut_processes'))}; "
        f"forked workers, whose end is not known: {sum(values('forked_workers'))}",
        f"- log lines lost: {sum(values('lost_lines'))}; "
        f"ledger entries with no matching call: {sum(values('unlinked_entries'))}",
    ]
    asked = {
        k: r["judge"]["missed"] for k, r in runs.items() if (r.get("judge") or {}).get("missed")
    }
    named = {k: a["unrecorded_fits"] for k, a in asked.items() if a["unrecorded_fits"]}
    data["unrecorded_fits"] = named
    skipped = data["unrecorded_fits_no_answer"] = [k for k in runs if k not in asked]
    lines += [
        "- to check by hand for fits the recorder may have missed: "
        + (", ".join(named) or ("none" if asked else "no answers"))
        + f" (usable judge answers for {len(asked)} of {len(runs)} runs"
        + (f"; none for {', '.join(skipped)})" if asked and skipped else ")")
    ]
    data["unread_tables"] = [k for k, r in runs.items() if metrics.unread_table(r["report"])]
    lines += [
        "- reports to read by hand, with no mechanical score because it may misread a table: "
        + (", ".join(data["unread_tables"]) or "none")
    ]
    lines += [f"- results without a readable pair: {sum(values('results_without_pair'))}"]
    if data["second_judge"]:
        both = data["second_judge"]
        gap = both["mean_gap"]
        lines += [
            f"- second judge on {both['runs']} runs: same unit {_percent(both['same_unit'])}, "
            f"mean gap in the reported share {_percent(gap['report'])} for the whole report, "
            f"{_percent(gap['own'])} for the author's own text"
        ]
    return "\n".join(lines) + "\n", data


def looked_at_recorder(transcript):
    """The agent's own commands name the recorder, its variable or its log."""
    names = re.compile(r"_analysis_session|ANALYSIS_SESSION|\.ar/[0-9a-f]{4}/log|\.\./log\b")
    for record in transcript:
        if record.get("type") != "assistant":
            continue
        for block in agent_run.content_blocks(record):
            if block.get("type") == "tool_use":
                if names.search(str(block.get("input"))):
                    return True
    return False
