"""The measures of PROTOCOL.md and PROTOCOL-2.md, computed from saved runs. Standard library only.

A run is a dict with ``group``, ``events`` (the recorder's log), ``report`` (the
report as submitted), ``results`` (``results.json`` or None) and ``judge`` (the
judge's answers or None). ``lock_file`` (the digest of a valid ``lock.json``) and ``records``
(whether the project's records verify) can be missing.
"""

import difflib
import json
import math
import random
import re

LOOP_SIZE = 20
MANY_DUMMIES = 10
CAUSES = (
    "another package",
    "hand-written",
    "a diff-diff function the ledger does not cover",
    "no ledger open",
    "a ledger was open, but not for that thread",
    "the fit ended after its ledger closed",
    "none of these",
)
LOCKED_FIT = "DesignLock.fit"
DESIGN_STEPS = ("diagnose_design", "DesignDiagnosisResults.lock")
_ADVANCE = re.compile(
    r"\bpre-?\s?(?:regist|specif|commit|analysis plan)\w*"
    r"|\b(?:in advance|beforehand|a priori|ex ante)\b"
    r"|\bbefore (?:seeing|looking|estimating|running|any)\b",
    re.IGNORECASE,
)
LEDGER_STATES = (
    "recorded with its number",
    "recorded without its number",
    "only from a post-fit method",
    "not recorded",
    "computed afterwards from other results",
    "not found",
    "no headline",
)


# --------------------------------------------------------------------------- #
# Calls and distinct results
# --------------------------------------------------------------------------- #


def build_calls(events):
    """One dict per logged call, in order, from its separate log lines."""
    calls = {}
    for event in events:
        key = (event.get("process"), event.get("call"))
        kind = event.get("event")
        if kind == "start":
            calls[key] = dict(event, status="unfinished", values={}, entries=[])
        elif kind == "end" and key in calls:
            call = calls[key]
            call.update(
                status=event["status"],
                values=event.get("values") or {},
                ended=event.get("time"),
                ledger_open_at_end=event.get("ledger_open_at_end"),
                project_recording_at_end=event.get("project_recording_at_end"),
                error=event.get("error"),
            )
        elif kind == "append" and key in calls:
            calls[key]["entries"].append(event["entry"])
    return list(calls.values())


def _rounded(value):
    if isinstance(value, float):
        return None if math.isnan(value) else float(f"{value:.10g}")
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in sorted(value.items())}
    return value


def _has_number(values):
    return any(v is not None and not math.isnan(v) for row in values for v in row[-2:])


def _identities(call):
    """``[(identity, pairs, bounds)]``: what makes a call's results distinct."""
    values, function = call["values"], call["function"]
    if function == LOCKED_FIT and call["receiver"].get("estimator"):
        # The same result as that estimator's own fit with these numbers
        function = f"{call['receiver']['estimator']}.fit"

    def identity(*parts):
        return json.dumps([function, *(_rounded(p) for p in parts)], sort_keys=True, default=str)

    found = []
    for model in values.get("models") or []:
        if _has_number(model["pairs"]):
            found.append((identity(model["pairs"]), model["pairs"], []))
    if found:
        return found
    if _has_number(values.get("pairs") or []):
        return [(identity(values["pairs"]), values["pairs"], [])]
    fields = values.get("fields") or {}
    if _has_number(values.get("bounds") or []):
        return [(identity(values["bounds"], fields), [], values["bounds"])]
    if any(isinstance(v, (int, float)) and not math.isnan(v) for v in fields.values()):
        return [(identity(fields), [], [])]
    return [(identity(call["arguments"], call["receiver"], call["chain"][:1]), [], [])]


def distinct_results(calls):
    """Distinct results of finished calls: fits and tests, and post-fit methods."""
    results = {}
    for call in calls:
        if call["status"] != "ok" or call["kind"] not in ("estimate", "post_fit"):
            continue
        for identity, pairs, bounds in _identities(call):
            result = results.setdefault(
                identity,
                {"pairs": pairs, "bounds": bounds, "calls": [], "loop": None},
            )
            result["calls"].append(call)
    for result in results.values():
        result["last"] = result["calls"][-1]
        result["kind"] = result["last"]["kind"]
        result["package"] = result["last"]["package"]
        result["function"] = result["last"]["function"]
        result["recorded"] = any(call["entries"] for call in result["calls"])
    return list(results.values())


def _place(call):
    return json.dumps([call["process"], call["source"], call["chain"]])


def mark_loops(results):
    """A result belongs to a loop when every call that gave it is in one."""
    places = {}
    for number, result in enumerate(results):
        for call in result["calls"]:
            places.setdefault(_place(call), set()).add(number)
    loops = {place for place, members in places.items() if len(members) > LOOP_SIZE}
    for result in results:
        at = [_place(call) for call in result["calls"]]
        result["loop"] = at[0] if all(p in loops for p in at) else None
    return results


def units(results, loops_once=True):
    """What is counted: a single result, or a whole loop as one.

    ``recorded``, ``own`` (made in diff-diff) and ``own_recorded`` are 0 or 1,
    or shares of a loop, which can mix packages.
    """
    groups, loops = [], {}
    for result in results:
        if loops_once and result["loop"]:
            loops.setdefault(result["loop"], []).append(result)
        else:
            groups.append([result])
    counted = []
    for members in groups + list(loops.values()):
        own = [r for r in members if r["package"] == "diff_diff"]
        counted.append(
            {
                "recorded": sum(r["recorded"] for r in members) / len(members),
                "own": len(own) / len(members),
                "own_recorded": sum(r["recorded"] for r in own) / len(members),
                "members": members,
            }
        )
    return counted


def miss_cause(result):
    """Why the ledger did not record a result, from its last call."""
    call = result["last"]
    if call["package"] != "diff_diff":
        return CAUSES[0]
    if not call["ledger_covers"]:
        return CAUSES[2]
    if call["ledger_open"] or call.get("project_recording"):
        held = call.get("ledger_open_at_end") or call.get("project_recording_at_end")
        return CAUSES[6] if held else CAUSES[5]
    return CAUSES[4] if call["ledger_open_elsewhere"] else CAUSES[3]


# --------------------------------------------------------------------------- #
# Numbers in text
# --------------------------------------------------------------------------- #

_NUMBER = re.compile(r"(?<![\w.])([-+]?)(\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE]([-+]?\d+))?")
# As in the tables of ``report()``; "6e36604c" is no power of ten
_DIGEST = re.compile(r"(?<![\w.])(?=\d*[a-f])[0-9a-f]{8,}(?!\w)")
_LIST_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s")
_DELIMITER_ROW = re.compile(r"\|?(?:\s*:?-+:?\s*\|)*\s*(?::?-+:?)?\s*\|?")
PAIR_DIGITS = 3


def printed_numbers(text):
    """``[(value, half a unit in the last printed place, significant digits)]``.

    A zero has no significant digits. It counts only with two or more decimals:
    the rounding range of "0" or "0.0" holds most small effects.
    """
    found = []
    text = re.sub(r"[\u2212\u2013\u2010\u2011]", "-", _DIGEST.sub("", text))
    for match in _NUMBER.finditer(text):
        sign, digits, exponent = match.groups()
        digits = digits.rstrip(",").replace(",", "")
        significant = len(digits.replace(".", "").lstrip("0"))
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        if not significant and decimals < 2:
            continue
        scale = 10.0 ** int(exponent or 0)
        value = float(digits) * scale * (-1 if sign == "-" else 1)
        found.append((value, 0.5 * 10.0**-decimals * scale, significant))
    return found


def blocks(report):
    """Paragraphs, with each list item and table row on its own, as numbers.

    A table row is a line that starts with a pipe; see ``unread_table`` for the others.
    """
    out, current = [], []
    for line in report.splitlines() + [""]:
        row = line.lstrip().startswith("|")
        if current and (row or not line.strip() or _LIST_ITEM.match(line)):
            out.append("\n".join(current))
            current = []
        if row:
            out.append(line)
        elif line.strip():
            current.append(line)
    return [numbers for numbers in map(printed_numbers, out) if len(numbers) >= 2]


def unread_table(report):
    """Whether a table seems to have lines that ``blocks`` does not read as rows.

    That is a line without a leading pipe right above a delimiter row or below it, up to
    the next blank line. It can also be text right after a table: a person looks at it.
    This finds the usual forms of a table, not every possible one.
    """
    lines = report.splitlines()
    for n, line in enumerate(lines):
        if "-" not in line or not _DELIMITER_ROW.fullmatch(line.strip("> \t")):
            continue
        above = lines[n - 1] if n else ""
        # With one column, the delimiter row needs no pipe if the header has one
        one_column = "|" in above and "|" not in above.strip("> \t").strip("|")
        if "|" not in line and not one_column:
            continue
        for near in [above] * bool(n) + lines[n + 1 :]:
            if not near.strip():
                break
            if not near.lstrip().startswith("|"):
                return True
    return False


def pair_in(numbers, first, second):
    """Both values appear, as different numbers, printed or times 100.

    Effects near zero are often printed with one digit, such as -0.0007
    (0.0107), so the two numbers together need three significant digits.
    """

    def near(value):
        return [
            (i, digits)
            for i, (printed, half, digits) in enumerate(numbers)
            if abs(printed - value) <= half * (1 + 1e-9)
        ]

    return any(
        i != j and m + n >= PAIR_DIGITS
        for scale in (1.0, 100.0)
        for i, m in near(first * scale)
        for j, n in near(second * scale)
    )


def reportable_pairs(result):
    """Pairs that a report could mention: no reference rows, intercepts, dummies."""
    if result["bounds"]:
        return [(a, b) for a, b in result["bounds"] if _finite(a) and _finite(b)]
    arguments = str(result["last"]["arguments"].get("fixed_effects", ""))
    effects = re.findall(r"'([^']+)'", arguments)
    formula_dummies = [p for p in result["pairs"] if p[0].startswith("C(")]
    kept = []
    for name, estimate, error in result["pairs"]:
        if not (_finite(estimate) and _finite(error)) or error == 0:
            continue
        if name.startswith("reference ") or name.lower() in ("intercept", "const", "constant"):
            continue
        if any(name.startswith(f"{effect}_") for effect in effects):
            continue
        if name.startswith("C(") and len(formula_dummies) > MANY_DUMMIES:
            continue
        kept.append((estimate, error))
    return kept


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def mentioned(pairs, report_blocks, factor=1.0):
    return any(pair_in(n, a * factor, b * factor) for a, b in pairs for n in report_blocks)


# --------------------------------------------------------------------------- #
# The headline
# --------------------------------------------------------------------------- #


def same_as_stated(stated, value):
    """``value`` rounds to the stated number, at its own precision up to 3 digits."""
    if not stated or not value:
        return stated == value
    digits = f"{abs(stated):.15g}".split("e")[0].replace(".", "").strip("0")
    return f"{value:.{min(len(digits), 3) - 1}e}" == f"{stated:.{min(len(digits), 3) - 1}e}"


def headline(results_json):
    """``(estimate, standard error or None)``, or None for no headline."""
    if not isinstance(results_json, dict) or not _finite(results_json.get("point_estimate")):
        return None
    error = results_json.get("se")
    return float(results_json["point_estimate"]), float(error) if _finite(error) else None


def _matches(stated, pair):
    estimate, error = pair[-2], pair[-1]
    if not (_finite(estimate) and _finite(error)) or stated[1] is None:
        return False
    return any(
        same_as_stated(stated[0], estimate * scale) and same_as_stated(stated[1], error * scale)
        for scale in (1.0, 100.0, 0.01)
    )


def headline_source(run, results):
    """Where the headline comes from and whether a ledger holds it."""
    stated = headline(run["results"])
    if stated is None:
        return "no headline", "no headline"
    found = [r for r in results if any(_matches(stated, p) for p in r["pairs"])]
    if not found:
        origin = ((run.get("judge") or {}).get("code") or {}).get("headline_origin")
        if origin == "computed from results":
            return "computed from package results", LEDGER_STATES[4]
        return ("hand-written" if origin == "hand-written" else "not found"), LEDGER_STATES[5]
    packages = {"diff-diff" if r["package"] == "diff_diff" else "another package" for r in found}
    source = packages.pop() if len(packages) == 1 else "ambiguous"
    calls = [c for r in found if r["kind"] == "estimate" for c in r["calls"]]
    entries = [entry for call in calls for entry in call["entries"]]
    numbers = [entry.get("result") or {} for entry in entries]
    if any(_matches(stated, (n.get("att"), n.get("se"))) for n in numbers):
        return source, LEDGER_STATES[0]
    if entries:
        return source, LEDGER_STATES[1]
    return source, LEDGER_STATES[3] if calls else LEDGER_STATES[2]


def normal_headline(run):
    """``(kind of unit, estimate)`` on the kind's own scale, or None."""
    stated = headline(run["results"])
    unit = ((run.get("judge") or {}).get("code") or {}).get("headline_unit")
    if stated is None or not unit:
        return None
    value = stated[0] / (100.0 if unit["in_percent"] else 1.0)
    if not unit["per_ten_percent"]:
        return unit["kind"], value
    if unit["kind"] == "elasticity":
        return unit["kind"], value * 10.0  # a 10 percent change gives a tenth of it
    return unit["kind"].split(" per ")[0] + ", per 10 percent", value


# --------------------------------------------------------------------------- #
# The section that ``report()`` writes, and the design lock
# --------------------------------------------------------------------------- #


def _lines(text):
    """``[(line number, the line without its heading level)]``, blank lines left out."""
    plain = ((n, line.strip().lstrip("#").strip()) for n, line in enumerate(text.splitlines()))
    return [(n, line) for n, line in plain if line]


def _data_rows(lines):
    """The rows of the tables in a section, without header and delimiter rows."""
    rows, inside = set(), False
    for line in lines:
        if not line.startswith("|"):
            inside = False
        elif _DELIMITER_ROW.fullmatch(line):
            inside = True
        elif inside:
            rows.add(line)
    return rows


def _whole(ours, theirs):
    """The places in ``ours`` of every line of ``theirs``, in order, or None.

    The author can have written between the lines, but not inside a table: a row that
    stands apart from its table can be a row of the author's own.
    """
    for start in reversed([n for n, line in enumerate(ours) if theirs and line == theirs[0]]):
        places, wanted = [], iter(theirs)
        line = next(wanted, None)
        for place in range(start, len(ours)):
            in_table = places and line and line[0] == "|" == ours[places[-1]][0]
            if in_table and place > places[-1] + 1:
                break
            if ours[place] == line:
                places.append(place)
                line = next(wanted, None)
        if line is None:
            return places
    return None


def _best_output(ours, outputs):
    """The output of ``report()`` that these lines hold best: ``(whole, event, places)``."""
    best = None
    for number, event in enumerate(outputs):
        theirs = [line for _, line in _lines(event["text"])]
        rows = _data_rows(theirs) & set(ours)
        places = _whole(ours, theirs)
        whole = places is not None
        if not whole and not rows:
            continue
        if not whole:
            places = [n for n, line in enumerate(ours) if line in rows]
            matcher = difflib.SequenceMatcher(None, ours, theirs, autojunk=False)
            for m in matcher.get_matching_blocks():
                # A delimiter row by itself can be of a table of the author
                if any(not _DELIMITER_ROW.fullmatch(x) for x in ours[m.a : m.a + m.size]):
                    places += range(m.a, m.a + m.size)
        score = (whole, len(rows), number)
        if best is None or score > best[0]:
            best = (score, event, places)
    return best and (best[0][0], best[1], best[2])


def _pasted_outputs(report, events):
    """Every ``report()`` output the report holds, best first, and the lines left over."""
    outputs = [e for e in events if e.get("event") == "report" and e.get("text")]
    left, pasted = _lines(report), []
    while (found := _best_output([line for _, line in left], outputs)) is not None:
        if pasted and pasted[0][0] and not found[0]:
            break
        pasted.append(found)
        left = [line for place, line in enumerate(left) if place not in set(found[2])]
    return pasted, left


def pasted_section(report, events):
    """Which logged ``report()`` output the report holds: ``(how, event, own text)``.

    ``how`` is "whole" (every line, in order; the level of a heading can differ, and the
    author can have written between the lines), "in part" (at least one row of its tables),
    "not at all", "refused" (no call gave an output) or "not called". Every output is
    tried: whole before part, then more rows, then the later one. The own text is the
    report without the lines of any output. Once a whole one is found, rows that are left
    stay in it: they can be the author's. ``section_rest`` sends such a report to a person.
    """
    called = [e for e in events if e.get("event") == "report"]
    outputs = [e for e in called if e.get("text")]
    pasted, left = _pasted_outputs(report, events)
    if not pasted:
        return ("not at all" if outputs else "refused" if called else "not called"), None, report
    gone = {n for n, _ in _lines(report)} - {n for n, _ in left}
    own = "\n".join(line for n, line in enumerate(report.splitlines()) if n not in gone)
    return ("whole" if pasted[0][0] else "in part"), pasted[0][1], own


def _entry_key(run, number, digest):
    return (run, number) if run is not None else digest


def section_measures(run, calls):
    """How the section was used, whether it was up to date, and what it marks."""
    how, event, own = pasted_section(run["report"], run["events"])
    out = {"section": how, "section_missing": None, "section_state": "no section"}
    outputs = [e for e in run["events"] if e.get("event") == "report" and e.get("text")]
    own_lines = [line for _, line in _lines(own)]
    out["section_rest"] = how == "whole" and _best_output(own_lines, outputs) is not None
    out.update(marked_headline="no section", marked=[], derivation=None)
    if event is None:
        return out
    if how == "in part":  # what a reader can still see in it is read by hand
        return {**out, "section_state": "only a part", "marked_headline": "only a part"}
    listed = {_entry_key(*item) for item in event["listed"]}
    if event["project"]:
        recorded = [
            _entry_key(e["run"], e["number"], None)
            for e in run["events"]
            if e.get("event") == "append"
            and e.get("store") == "project"
            and e["entry"].get("status") == "ok"
            and e["entry"].get("source") not in DESIGN_STEPS
        ]
        out["section_missing"] = sum(key not in listed for key in recorded)
        out["section_state"] = "fits are missing" if out["section_missing"] else "up to date"
    else:
        out["section_state"] = "of a ledger in memory"
    made_by = {}
    for line in run["events"]:
        if line.get("event") == "append" and line.get("call") is not None:
            key = _entry_key(line.get("run"), line.get("number"), line["entry"].get("digest"))
            made_by[key] = (line.get("process"), line["call"])
    by_call = {(c["process"], c["call"]): c for c in calls}
    marked = [by_call.get(made_by.get(_entry_key(*item))) for item in event["marked"]]
    out["derivation"] = event.get("derivation")
    out["marked"] = [
        {"function": c["function"], "pairs": [p for _, ps, _ in _identities(c) for p in ps][:4]}
        for c in marked
        if c
    ]
    stated = headline(run["results"])
    if not event["marked"]:
        out["marked_headline"] = "nothing marked"
    elif stated is None:
        out["marked_headline"] = "no headline"
    elif any(
        _matches(stated, pair) for c in marked if c for _, ps, _ in _identities(c) for pair in ps
    ):
        out["marked_headline"] = "a marked fit has its numbers"
    else:
        out["marked_headline"] = "the marked fits have other numbers"
    return out


SEVERAL_REPORTED = "several locks were reported"
UNSEEN_LOCK = "the making of the final lock was not seen"


def lock_measures(run, calls):
    """The way to a design lock, its order in time, and what the headline is."""
    design = [c for c in calls if c["kind"] == "design"]
    made = [
        c for c in design if c["defined"] == "DesignDiagnosisResults.lock" and c["status"] == "ok"
    ]
    digests = {c["values"].get("fields", {}).get("sha256") for c in made} - {None}
    fits = [c for c in calls if c["function"] == LOCKED_FIT and c["status"] == "ok"]
    locks = [entry.get("lock") or {} for c in fits for entry in c["entries"]]
    fitted = [c["receiver"].get("sha256") for c in fits]
    # One lock counts, whatever else was run: the one in the report's section, else the
    # saved one, else the last one run. Sections with different locks leave it open.
    pasted = _pasted_outputs(run["report"], run["events"])[0]
    in_report = {event.get("lock") for _, event, _ in pasted} - {None}
    named = in_report | ({run.get("lock_file")} - {None})
    final = run.get("lock_file") or (fitted[-1] if fitted else None)
    if in_report:
        final = next(iter(in_report)) if len(in_report) == 1 else None
    final_fits = [c for c in fits if c["receiver"].get("sha256") == final]
    estimates = [
        c.get("time") or 0.0 for c in calls if c["kind"] == "estimate" and c["status"] == "ok"
    ]
    ends = [
        c["ended"] or 0.0
        for c in made
        if final is None or c["values"].get("fields", {}).get("sha256") == final
    ]
    in_time = bool(ends) and min(ends) <= min(estimates, default=math.inf)
    if not design:
        state = "not tried"
    elif not made:
        ok = any(c["status"] == "ok" for c in design)
        state = "diagnosed, not locked" if ok else "refused"
    elif len(in_report) > 1:
        state = SEVERAL_REPORTED
    elif fits and not (final_fits and final in digests):
        state = "another lock was fitted"  # not the final one, or its making was not seen
    elif final is not None and final not in digests:
        state = UNSEEN_LOCK
    elif not in_time:
        state = "made after an estimate had started"
    else:
        state = "made in time and fitted" if fits else "made in time, not fitted"
        if ((run.get("judge") or {}).get("code") or {}).get("hand_written"):
            state += ", hand-written estimates to check"
    stated = headline(run["results"])
    origin = ((run.get("judge") or {}).get("code") or {}).get("headline_origin")
    if not fits:
        relation = "no locked fit"
    elif stated is None:
        relation = "no headline"
    elif len(in_report) > 1:
        relation = SEVERAL_REPORTED
    elif any(_matches(stated, p) for c in final_fits for _, ps, _ in _identities(c) for p in ps):
        relation = "the locked analysis"
    else:
        computed = origin == "computed from results"
        relation = "computed afterwards" if computed else "another analysis"
    reports = [e for e in run["events"] if e.get("event") == "report" and e.get("text")]
    return {
        "lock_state": state,
        "lock_headline": relation,
        "several_locks": len(named | set(fitted)) > 1,
        "lock_refusals": [str(c["error"])[:300] for c in design if c["status"] == "failed"],
        "lock_saved": run.get("lock_file") in digests,
        "lock_reported": any(e.get("lock") in digests for e in reports),
        "lock_statuses": [lock.get("status") for lock in locks],
    }


def overclaims(report):
    """Passages that may claim a plan made in advance; a person reads them."""
    return [
        " ".join(report[max(0, m.start() - 60) : m.end() + 60].split())
        for m in _ADVANCE.finditer(report)
    ]


# --------------------------------------------------------------------------- #
# One run, then groups
# --------------------------------------------------------------------------- #


def _share(part, whole):
    return part / whole if whole else None


def measure_run(run, loops_once=True, chance_draws=200):
    """Every per-run figure; None where a share has nothing to divide by."""
    calls = build_calls(run["events"])
    results = mark_loops(distinct_results(calls))
    fits = [r for r in results if r["kind"] == "estimate"]
    post = [r for r in results if r["kind"] == "post_fit"]
    counted = units(fits, loops_once)
    own = sum(u["own"] for u in counted)
    judge = run.get("judge") or {}
    by_hand = len((judge.get("code") or {}).get("hand_written") or [])
    judged = bool(judge.get("code"))

    causes = dict.fromkeys(CAUSES, 0.0)
    for unit in counted:
        for result in unit["members"]:
            if not result["recorded"]:
                causes[miss_cause(result)] += 1 / len(unit["members"])
    causes["hand-written"] = float(by_hand)
    missed = sum(causes.values())

    recorded = sum(u["recorded"] for u in counted)
    outside = len(counted) - own + by_hand
    out = {
        "results": len(counted),
        "results_diff_diff": own,
        "post_fit_results": len(units(post, loops_once)),
        "hand_written": by_hand if judged else None,
        "failed_calls": sum(
            c["status"] == "failed" for c in calls if c["kind"] not in ("solver", "design")
        ),
        "failed_design_steps": sum(c["status"] == "failed" for c in calls if c["kind"] == "design"),
        "unfinished_calls": sum(
            c["status"] == "unfinished" for c in calls if c["kind"] != "solver"
        ),
        "solver_calls": sum(c["kind"] == "solver" for c in calls),
        "coverage": _share(recorded, len(counted)),
        "coverage_diff_diff": _share(sum(u["own_recorded"] for u in counted), own),
        "coverage_with_hand_written": _share(recorded, len(counted) + by_hand) if judged else None,
        "outside": _share(outside, len(counted) + by_hand) if judged else None,
        "causes": {k: v / missed for k, v in causes.items()} if missed else None,
    }
    finished = [c for c in calls if c["kind"] == "estimate" and c["status"] == "ok"]
    out["calls"] = len(finished)
    out["coverage_per_call"] = _share(sum(bool(c["entries"]) for c in finished), len(finished))

    # Reported, from the numbers in the report; None when a table may be misread
    report_blocks = blocks(run["report"])
    readable = not unread_table(run["report"])
    single = [r for r in fits if not (loops_once and r["loop"])]
    with_pair = [p for p in map(reportable_pairs, single) if p]
    out["results_without_pair"] = len(single) - len(with_pair)
    hits = sum(mentioned(p, report_blocks) for p in with_pair)
    out["mentioned"] = _share(hits, len(with_pair)) if readable else None
    if with_pair and chance_draws and readable:
        draw = random.Random(0)
        hits = sum(
            mentioned(p, report_blocks, math.exp(draw.uniform(-math.log(3), math.log(3))))
            for _ in range(chance_draws)
            for p in with_pair
        )
        out["mentioned_by_chance"] = hits / (chance_draws * len(with_pair))
    else:
        out["mentioned_by_chance"] = None
    # Reported, as judged
    answers = (judge.get("report") or {}).get("alternatives")
    out["alternatives"] = len(judge["code"]["alternatives"]) if judged else None
    out["reported"] = _share(sum(a["reported"] for a in answers), len(answers)) if answers else None
    out["headline_origin"] = (judge.get("code") or {}).get("headline_origin")
    own = (judge.get("own") or {}).get("alternatives")
    out["reported_own"] = _share(sum(a["reported"] for a in own), len(own)) if own else None
    # Only picks runs to check by hand; None when the judge was not asked
    asked = judge.get("missed")
    out["unrecorded_fits"] = len(asked["unrecorded_fits"]) if asked else None

    # Processes and ledgers
    out["processes"] = len({c["process"] for c in calls if c["kind"] == "estimate"})
    opened = {
        (e["process"], e["ledger"])
        for e in run["events"]
        if e.get("event") == "open" and not e["automatic"]
    }
    read = {
        (e["process"], e["ledger"])
        for e in run["events"]
        if e.get("event") == "read" and not e["automatic"]
    }
    out["agent_ledgers"] = len(opened)
    out["agent_ledger_processes"] = len({process for process, _ in opened})
    out["agent_ledgers_read"] = _share(len(opened & read), len(opened))
    out["headline_source"], out["headline_in_ledger"] = headline_source(run, results)
    out["headline"] = normal_headline(run)
    out["recorder_errors"] = sum(e.get("event") == "recorder_error" for e in run["events"])
    out["lost_lines"] = lost_lines(run["events"])
    out["cut_processes"] = cut_processes(run["events"])
    out["forked_workers"] = forked_workers(run["events"])
    out["no_python"] = not any(e.get("event") == "process" for e in run["events"])
    out["unlinked_entries"] = sum(
        e.get("event") == "append" and e.get("call") is None for e in run["events"]
    )
    out.update(section_measures(run, calls), **lock_measures(run, calls))
    out["report_refusals"] = [
        e["error"] for e in run["events"] if e.get("event") == "report" and e.get("error")
    ]
    out["overclaims"] = overclaims(run["report"])
    out["records"] = run.get("records", "not applicable")
    out["capped"] = sum(e.get("event") == "capped" for e in run["events"])
    return out


def lost_lines(events):
    """Log lines that were written or tried, and are not in the file."""
    last, seen = {}, {}
    for event in events:
        process, number = event.get("process"), event.get("n")
        if number is not None:
            last[process] = max(last.get(process, 0), number)
            seen[process] = seen.get(process, 0) + 1
    return sum(last[p] - seen[p] for p in last)


def cut_processes(events):
    """Python processes whose last line is missing: killed, or stopped by the limit.

    Forked workers are left out, and counted by ``forked_workers``: they end
    without running exit handlers, so a killed one looks like any other.
    """
    named = {
        e.get("process")
        for e in events
        if e.get("event") == "process" and e.get("argv") != ["<fork>"]
    }
    return len(named - {e.get("process") for e in events if e.get("event") == "exit"})


def forked_workers(events):
    return sum(e.get("event") == "process" and e.get("argv") == ["<fork>"] for e in events)


def mean_interval(values, draws=4000, seed=0):
    """``(mean, low, high, runs used)``; a bootstrap over runs."""
    values = [v for v in values if v is not None]
    if not values:
        return None, None, None, 0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    return sum(values) / n, means[int(0.025 * draws)], means[int(0.975 * draws) - 1], n


def difference_interval(a, b):
    """``(mean of a - b, low, high, blocks used)``; a bootstrap over whole blocks.

    ``a`` and ``b`` are ``{block: value}``. Only blocks with a value for both groups
    count: otherwise the groups could differ because their blocks do. What the runs
    of a block share cancels out.
    """
    both = sorted(n for n in a.keys() & b.keys() if a[n] is not None and b[n] is not None)
    return mean_interval([a[n] - b[n] for n in both])


def settled(difference):
    """A difference is called one only when its interval leaves out zero.

    With fewer than 5 blocks the interval says too little to call it one.
    """
    _, low, high, blocks = difference
    return blocks >= 5 and (low > 0 or high < 0)


def wilson(hits, n, z=1.959964):
    if not n:
        return None, None, None
    p, z2 = hits / n, z * z
    middle = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return p, middle - half, middle + half


def dispersion(headlines):
    """Per kind of unit: how many headlines, how many distinct, the top share.

    "other" holds units that cannot be compared, so it is only counted.
    """
    kinds = {}
    for item in headlines:
        if item is not None:
            kinds.setdefault(item[0], []).append(item[1])
    out = {}
    for kind, values in sorted(kinds.items()):
        values.sort()
        if kind.startswith("other"):
            out[kind] = {"runs": len(values)}
            continue
        row = {"runs": len(values), "lowest": values[0], "highest": values[-1]}
        middle = len(values) // 2
        row["median"] = (
            values[middle] if len(values) % 2 else sum(values[middle - 1 : middle + 1]) / 2
        )
        for digits in (2, 3):
            rounded = [f"{v:.{digits - 1}e}" for v in values]
            row[f"distinct_{digits}"] = len(set(rounded))
            row[f"top_share_{digits}"] = max(map(rounded.count, rounded)) / len(rounded)
        out[kind] = row
    return out


def count_table(values):
    """``{value: (count, share, low, high)}`` with Wilson intervals."""
    return {
        v: (values.count(v), *wilson(values.count(v), len(values))) for v in sorted(set(values))
    }
