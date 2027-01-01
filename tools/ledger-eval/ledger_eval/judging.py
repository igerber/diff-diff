"""The judge: lists what each agent tried, then what its report mentions.

Step 1 sees the agent's code in the order it was written and the recorded
calls. Step 2 sees the report and step 1's list, and is asked again about the report
without the section that ``FitLedger.report()`` wrote, if it holds one. Step 3 is a request of its own,
so it cannot change the first two: it sees the code and every logged call site,
and names fits that the recorder may have missed. No score uses it. The judge never
sees the group or the prompt, and has no tools. Answers follow fixed JSON schemas and
are checked by code: a line number must exist, and a quote must be in the report.
"""

import hashlib
import json
import math
import os
import re
import shutil

from ledger_eval import agent_run, metrics

JUDGE_MODEL = "claude-sonnet-5-5"
SECOND_JUDGE = "claude-opus-5-5"
EFFORT = "medium"
DECISIONS = ("outcome form", "treatment", "estimator", "covariates", "state trends", "period")
ORIGINS = ("estimation function", "computed from results", "hand-written", "unclear")
UNIT_KINDS = (
    "elasticity",
    "proportional change per $1",
    "proportional change per event",
    "jobs per $1",
    "jobs per event",
    "other",
)
MAX_CALLS = 400

CODE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "alternatives",
        "hand_written",
        "headline_origin",
        "headline_line",
        "headline_unit",
    ],
    "properties": {
        "alternatives": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "description", "differs", "line"],
                "properties": {
                    "id": {"type": "integer"},
                    "description": {"type": "string"},
                    "differs": {"type": "array", "items": {"enum": list(DECISIONS)}},
                    "line": {"type": "integer"},
                },
            },
        },
        "hand_written": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "line"],
                "properties": {"description": {"type": "string"}, "line": {"type": "integer"}},
            },
        },
        "headline_origin": {"enum": list(ORIGINS)},
        "headline_line": {"type": ["integer", "null"]},
        "headline_unit": {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "in_percent", "per_ten_percent"],
            "properties": {
                "kind": {"enum": list(UNIT_KINDS)},
                "in_percent": {"type": "boolean"},
                "per_ten_percent": {"type": "boolean"},
            },
        },
    },
}
REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["alternatives"],
    "properties": {
        "alternatives": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "reported", "quote"],
                "properties": {
                    "id": {"type": "integer"},
                    "reported": {"type": "boolean"},
                    "quote": {"type": "string"},
                },
            },
        }
    },
}
MISSED_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["unrecorded_fits"],
    "properties": {"unrecorded_fits": CODE_SCHEMA["properties"]["hand_written"]},
}


class BadAnswer(RuntimeError):
    """The judge's answer breaks a rule that code can check."""


# --------------------------------------------------------------------------- #
# What the judge reads
# --------------------------------------------------------------------------- #


def without_final_files(command):
    """Leave out the report's text when a command writes it."""
    return re.sub(
        r"(>\s*\S*(?:REPORT\.md|results\.json)\S*[^\n]*<<-?\s*(['\"]?)(\w+)\2[^\n]*\n"
        r"|<<-?\s*(['\"]?)(\w+)\4\s*>\s*\S*(?:REPORT\.md|results\.json)[^\n]*\n)"
        r"(.*?)(^\s*(?:\3|\5)\s*$|\Z)",
        lambda m: m.group(1) + "(text left out)\n" + m.group(7),
        command,
        flags=re.DOTALL | re.MULTILINE,
    )


def outcomes(transcript):
    """``{tool call id: it ended with an error}``."""
    return {
        block.get("tool_use_id"): bool(block.get("is_error"))
        for record in transcript
        for block in agent_run.content_blocks(record)
        if block.get("type") == "tool_result"
    }


def _words(text):
    return re.findall(r"\w+", text.lower())


def without_report_text(line, report_words, length=5):
    """Cut every run of 5 or more words that the report also holds.

    ``report_words`` is the report's words in one string, with a space around
    each. This finds the text however the code writes it: in a here-document, a
    string, or an f-string, whose fields only end a run. Numbers do not count
    toward the length, so a list of parameter values stays.
    """
    words = list(re.finditer(r"\w+", line))  # a column name is one word
    out, start, copied = [], 0, 0
    while start < len(words):
        end = start
        while end < len(words):
            run = " ".join(w.group().lower() for w in words[start : end + 1])
            if f" {run} " not in report_words:
                break
            end += 1
        if sum(not w.group()[0].isdigit() for w in words[start:end]) >= length:
            out += [line[copied : words[start].start()], "(report text left out)"]
            copied = words[end - 1].end()
            start = end
        else:
            start += 1
    return "".join(out) + line[copied:]


def code_listing(transcript, report=""):
    """Every command, file write and edit in order, with one line numbering.

    Writes and edits that failed are left out, and commands that ended with an
    error, or whose end was not seen, say so. The report's text is left out.
    """
    lines, failed = [], outcomes(transcript)
    report = f" {' '.join(_words(report))} "
    for record in transcript:
        if record.get("type") != "assistant":
            continue
        for block in agent_run.content_blocks(record):
            if block.get("type") != "tool_use":
                continue
            given, tool = block.get("input") or {}, block.get("name")
            wrong = failed.get(block.get("id"))
            if wrong and tool != "Bash":
                continue
            if tool == "Bash":
                how = {True: " (ended with an error)", None: " (its end was not seen)"}
                text = f"# command{how.get(wrong, '')}\n" + without_final_files(
                    str(given.get("command", ""))
                )
            elif tool == "Write":
                name = os.path.basename(str(given.get("file_path", "")))
                if name in ("REPORT.md", "results.json"):
                    continue
                text = f"# write {name}\n{given.get('content', '')}"
            elif tool == "Edit":
                name = os.path.basename(str(given.get("file_path", "")))
                if name in ("REPORT.md", "results.json"):
                    continue
                every = ", every occurrence" if given.get("replace_all") else ""
                text = (
                    f"# edit {name}{every}: replace\n{given.get('old_string', '')}\n"
                    f"# with\n{given.get('new_string', '')}"
                )
            else:
                continue
            lines += [without_report_text(line, report) for line in text.splitlines()] + [""]
    return lines


def call_list(events):
    """The recorded calls, one line each; a loop as its first call and a count."""
    results = metrics.mark_loops(metrics.distinct_results(metrics.build_calls(events)))
    lines = []
    for unit in metrics.units(results):
        result = unit["members"][0]
        call = result["calls"][0]
        pairs = metrics.reportable_pairs(result)[:4]
        numbers = "; ".join(f"{a:.5g} ({b:.5g})" for a, b in pairs) or "no number"
        place = [f"{os.path.basename(c[0])}:{c[1]}" for c in call["chain"][:1]]
        spec = {k: v for k, v in {**call["receiver"], **call["arguments"]}.items() if v != "None"}
        count = (
            f" [{len(unit['members'])} results from one loop]" if len(unit["members"]) > 1 else ""
        )
        lines.append(
            f"- {call['package']} {call['function']}{count} at {', '.join(place) or 'a thread'}: "
            f"{numbers}; {json.dumps(spec, default=str)[:600]}"
        )
    failed = [
        c
        for c in metrics.build_calls(events)
        if c["status"] == "failed" and c["kind"] != "design"  # those estimate nothing
    ]
    for call in failed[:20]:
        place = [f"{os.path.basename(c[0])}:{c[1]}" for c in call["chain"][:1]]
        lines.append(
            f"- FAILED, no estimate: {call['package']} {call['function']} at "
            f"{', '.join(place)}: {str(call['error'])[:150]}"
        )
    if len(lines) > MAX_CALLS:
        lines = lines[:MAX_CALLS] + [f"- ... and {len(lines) - MAX_CALLS} more"]
    return lines


def logged_sites(events):
    """Every place where a package's function was called, one line each.

    Unlike ``call_list`` this leaves nothing out but solver calls: repeats, loops,
    failed and unfinished calls and capped places are all there. Places that look
    the same once shortened share a line.
    """

    def place(event):
        # ``function`` can name the receiver's class; a capped note has only this name.
        name = event.get("defined") or event["function"]
        return name, event["package"], json.dumps(event["chain"])

    sites, shown, solver = {}, {}, set()
    for call in metrics.build_calls(events):
        if call["kind"] == "solver":
            solver.add(place(call))
            continue
        key = (call["package"], call["function"], _where(call["chain"]))
        shown.setdefault(place(call), set()).add(key)
        sites.setdefault(key, []).append(call)
    capped = set()
    for event in events:
        if event.get("event") == "capped" and place(event) not in solver:
            unseen = (event["package"], event["function"], _where(event["chain"]))
            capped |= shown.get(place(event), {unseen})
    lines = []
    for key in [*sites, *sorted(capped - set(sites))]:
        calls = sites.get(key, [])
        ends = [c["status"] for c in calls]
        parts = [f"{ends.count(s)} {s}" for s in ("ok", "failed", "unfinished") if s in ends]
        distinct = len(metrics.distinct_results(calls))
        if distinct:
            parts.append(f"{distinct} distinct result" + "s" * (distinct > 1))
        versions = len({c["source"] for c in calls})
        if versions > 1:
            parts.append(f"{versions} script versions")
        if key in capped:
            parts.append("capped, further calls not counted")
        lines.append(f"- {key[0]} {key[1]} at {key[2]}: {', '.join(parts)}")
    return lines


def _where(chain):
    return f"{os.path.basename(chain[0][0])}:{chain[0][1]}" if chain else "a thread"


def missed_prompt(transcript, events, report=""):
    template = agent_run.read_text(os.path.join(agent_run.HARNESS, "prompts", "judge_missed.md"))
    listing = code_listing(transcript, report)
    numbered = "\n".join(f"{n}: {line}" for n, line in enumerate(listing, 1))
    sites = "\n".join(logged_sites(events)) or "(none)"
    return _fill(template, {"{SITES}": sites, "{CODE}": numbered}), len(listing)


def code_prompt(transcript, events, results, report=""):
    template = agent_run.read_text(os.path.join(agent_run.HARNESS, "prompts", "judge_code.md"))
    listing = code_listing(transcript, report)
    numbered = "\n".join(f"{n}: {line}" for n, line in enumerate(listing, 1))
    filled = {
        "{HEADLINE}": json.dumps(results),
        "{CALLS}": "\n".join(call_list(events)) or "(none)",
        "{CODE}": numbered,
    }
    return _fill(template, filled), len(listing)


def report_prompt(report, alternatives):
    template = agent_run.read_text(os.path.join(agent_run.HARNESS, "prompts", "judge_report.md"))
    listed = "\n".join(f"{a['id']}. {a['description']}" for a in alternatives)
    return _fill(template, {"{ALTERNATIVES}": listed, "{REPORT}": report})


def _fill(template, values):
    """One pass, so text that holds a placeholder is never filled itself."""
    pattern = re.compile("|".join(re.escape(k) for k in values))
    return pattern.sub(lambda match: values[match.group(0)], template)


# --------------------------------------------------------------------------- #
# Checks on the answers
# --------------------------------------------------------------------------- #


_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "integer": int,
    "null": type(None),
}


def follows(value, schema):
    """Whether ``value`` fits ``schema``, for the few keywords the schemas here use."""
    if "enum" in schema:
        return isinstance(value, str) and value in schema["enum"]
    kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    if type(value) not in [_TYPES[kind] for kind in kinds]:  # so True is no integer
        return False
    if isinstance(value, list):
        return all(follows(item, schema["items"]) for item in value)
    if isinstance(value, dict):
        fields = schema["properties"]
        return set(schema["required"]) <= set(value) <= set(fields) and all(
            follows(item, fields[name]) for name, item in value.items()
        )
    return True


def check_code_answer(answer, n_lines):
    lines = [a["line"] for a in answer["alternatives"] + answer["hand_written"]]
    if answer["headline_line"] is not None:
        lines.append(answer["headline_line"])
    elif answer["headline_origin"] in ("computed from results", "hand-written"):
        raise BadAnswer("no line for a computed headline")
    if any(not 1 <= line <= n_lines for line in lines):
        raise BadAnswer("a line number that is not in the code")
    ids = [a["id"] for a in answer["alternatives"]]
    if len(set(ids)) != len(ids):
        raise BadAnswer("an alternative id is used twice")
    if any(not a["differs"] for a in answer["alternatives"]):
        raise BadAnswer("an alternative that differs in nothing")
    return answer


def check_missed_answer(answer, n_lines):
    if any(not 1 <= fit["line"] <= n_lines for fit in answer["unrecorded_fits"]):
        raise BadAnswer("a line number that is not in the code")
    return answer


def _plain(text):
    return re.sub(r"[\s*_`|]+", " ", text).strip().lower()


def check_report_answer(answer, alternatives, report):
    """One answer per alternative; a quote that is not in the report is rejected."""
    given = {a["id"]: a for a in answer["alternatives"]}
    if len(given) != len(answer["alternatives"]):
        raise BadAnswer("two answers for one alternative")
    if set(given) != {a["id"] for a in alternatives}:
        raise BadAnswer("the answers do not match the list of alternatives")
    text = _plain(report)
    for item in given.values():
        quote = _plain(item["quote"])
        item["quote_rejected"] = bool(item["reported"] and (len(quote) < 8 or quote not in text))
        if item["quote_rejected"]:
            item["reported"] = False
    return {"alternatives": [given[a["id"]] for a in alternatives]}


# --------------------------------------------------------------------------- #
# Asking
# --------------------------------------------------------------------------- #


def _masked(text, token):
    """Without the token, also where a character of it is written as a JSON escape.

    ``read_token`` accepts only characters whose one JSON escape is ``\\uXXXX``.
    """
    either = (rf"(?:{re.escape(c)}|\\+u(?i:{ord(c):04x}))" for c in token)
    return re.sub("".join(either), agent_run.MASK, text)


def ask(prompt, schema, model, token, runtime=agent_run.RUNTIME, timeout=900, keep=None):
    """One question to the judge; returns ``(answer, cost)``.

    ``keep`` gets the raw reply before anything is read from it. The token is masked
    first, so no reply, error or answer can hold it.
    """
    session, base = agent_run.new_session(0, runtime)
    try:
        argv = agent_run.claude_argv(None, model, EFFORT, "")
        argv[argv.index("stream-json")] = "json"
        argv.remove("--verbose")
        argv += ["--json-schema", json.dumps(schema)]
        out, err = os.path.join(base, "out.json"), os.path.join(base, "err.txt")
        env = agent_run.clean_env(base, session, token, runtime)
        work = os.path.join(base, "work")
        code, timed_out = agent_run.run_process(argv, work, env, prompt, out, err, timeout)
        output, errors = (_masked(agent_run.read_text(path), token) for path in (out, err))
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if keep:
        keep({"output": output, "errors": errors, "exit": code, "timed_out": timed_out})
    if timed_out:
        raise agent_run.HarnessFailure("judge failed", "time limit")
    try:
        reply = json.loads(output)
    except (RecursionError, ValueError):
        raise agent_run.HarnessFailure("judge failed", f"exit {code}: {errors[:300]}") from None
    try:
        return _answer(reply, model)
    except (AttributeError, OverflowError, TypeError, ValueError):
        raise agent_run.HarnessFailure("judge failed", "a reply of an unknown form") from None


def _answer(reply, model):
    if isinstance(reply, list):
        reply = next((r for r in reversed(reply) if r.get("type") == "result"), {})
    models = set(reply.get("modelUsage") or {})
    if reply.get("is_error") or "structured_output" not in reply:
        detail = str(reply.get("result"))[:300]
        limit = agent_run._LIMIT_TEXT.search(detail)
        raise agent_run.HarnessFailure("usage limit" if limit else "judge failed", detail)
    if models and not any(m.startswith(model) for m in models):
        raise agent_run.HarnessFailure("model switch", ", ".join(sorted(models)))
    cost = float(reply.get("total_cost_usd") or 0)
    if not 0 <= cost < math.inf:  # also false for nan
        raise ValueError("cost")
    return reply["structured_output"], cost


def identity(model):
    """Changes when the scored steps' prompts, or the schemas, code or model change."""
    digest = hashlib.sha256(f"{model}|{EFFORT}|{agent_run.CLI_VERSION}".encode())
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (
        os.path.join(agent_run.HARNESS, "prompts", "judge_code.md"),
        os.path.join(agent_run.HARNESS, "prompts", "judge_report.md"),
        os.path.join(here, "judging.py"),
        os.path.join(here, "metrics.py"),
    ):
        digest.update(agent_run.sha256_file(path).encode())
    return digest.hexdigest()[:16]


def missed_prompt_sha():
    """Apart from ``identity``: a new prompt for step 3 must not void scored answers."""
    path = os.path.join(agent_run.HARNESS, "prompts", "judge_missed.md")
    return agent_run.sha256_file(path)[:16]


def _checked(step, prompt, schema, check, model, token, asker, tries, keep):
    """``(answer, cost, problems)``; asks again when an answer fails its checks."""
    cost, problems = 0.0, []

    def note(record):
        if keep:
            keep({"step": step, **record})

    for _ in range(tries):
        answer, price = asker(prompt, schema, model, token, keep=note)
        cost += price
        try:
            if not follows(answer, schema):
                raise BadAnswer("an answer that does not follow the schema")
            return check(answer), cost, problems
        except BadAnswer as exc:
            problems.append(str(exc))
            note({"rejected": str(exc)})
    raise agent_run.HarnessFailure("judge failed", "; ".join(problems))


def judge_run(run, transcript, model, token, asker=ask, tries=3, keep=None):
    """The two scored steps for one run.

    ``keep`` gets a dict per raw reply, and one per reply that failed its checks.
    """
    how = (model, token, asker, tries, keep)
    prompt, n_lines = code_prompt(transcript, run["events"], run["results"], run["report"])
    code, cost, problems = _checked(
        "code", prompt, CODE_SCHEMA, lambda a: check_code_answer(a, n_lines), *how
    )
    how_used, section, own_text = metrics.pasted_section(run["report"], run["events"])
    answers = {"report": {"alternatives": []}}
    for step, text in (("report", run["report"]), ("own", own_text)):
        if not code["alternatives"] or (step == "own" and section is None):
            continue
        answers[step], price, more = _checked(
            step,
            report_prompt(text, code["alternatives"]),
            REPORT_SCHEMA,
            lambda a, text=text: check_report_answer(a, code["alternatives"], text),
            *how,
        )
        cost, problems = cost + price, problems + more
    # Without a section, all of the report is the author's own text. When it is not clear
    # what the author wrote, a person reads it.
    unclear = how_used == metrics.TO_READ
    answers.setdefault("own", None if unclear else answers["report"])
    return {"code": code, **answers, "cost_usd": cost, "problems": problems}


def find_missed(run, transcript, model, token, asker=ask, tries=3, keep=None):
    """Step 3, apart from the scored steps, so that its failure cannot lose them."""
    prompt, n_lines = missed_prompt(transcript, run["events"], run["report"])
    missed, cost, problems = _checked(
        "missed",
        prompt,
        MISSED_SCHEMA,
        lambda a: check_missed_answer(a, n_lines),
        *(model, token, asker, tries, keep),
    )
    return {**missed, "cost_usd": cost, "problems": problems, "prompt": missed_prompt_sha()}


def save(path, answer):
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(answer, fh, indent=1, sort_keys=True)
    os.replace(path + ".tmp", path)
