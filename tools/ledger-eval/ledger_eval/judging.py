"""The judge: lists what each agent tried, then what its report mentions.

Step 1 sees the agent's code in the order it was written and the recorded
calls. Step 2 sees the report and step 1's list. The judge never sees the
group or the prompt, and has no tools. Answers follow fixed JSON schemas and are
checked by code: a line number must exist, and a quote must be in the report.
"""

import hashlib
import json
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
    failed = [c for c in metrics.build_calls(events) if c["status"] == "failed"]
    for call in failed[:20]:
        place = [f"{os.path.basename(c[0])}:{c[1]}" for c in call["chain"][:1]]
        lines.append(
            f"- FAILED, no estimate: {call['package']} {call['function']} at "
            f"{', '.join(place)}: {str(call['error'])[:150]}"
        )
    if len(lines) > MAX_CALLS:
        lines = lines[:MAX_CALLS] + [f"- ... and {len(lines) - MAX_CALLS} more"]
    return lines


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


def _plain(text):
    return re.sub(r"[\s*_`|]+", " ", text).strip().lower()


def check_report_answer(answer, alternatives, report):
    """Keep one answer per alternative; a quote that is not there is rejected."""
    given = {a["id"]: a for a in answer["alternatives"]}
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


def ask(prompt, schema, model, token, runtime=agent_run.RUNTIME, timeout=900):
    """One question to the judge; returns ``(answer, cost)``."""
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
        if timed_out:
            raise agent_run.HarnessFailure("judge failed", "time limit")
        try:
            reply = json.loads(agent_run.read_text(out))
        except ValueError:
            detail = agent_run.read_text(err)[:300].replace(token, "<token>")
            raise agent_run.HarnessFailure("judge failed", f"exit {code}: {detail}") from None
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if isinstance(reply, list):
        reply = next((r for r in reversed(reply) if r.get("type") == "result"), {})
    models = set(reply.get("modelUsage") or {})
    if reply.get("is_error") or "structured_output" not in reply:
        detail = str(reply.get("result"))[:300]
        limit = agent_run._LIMIT_TEXT.search(detail)
        raise agent_run.HarnessFailure("usage limit" if limit else "judge failed", detail)
    if models and not any(m.startswith(model) for m in models):
        raise agent_run.HarnessFailure("model switch", ", ".join(sorted(models)))
    return reply["structured_output"], reply.get("total_cost_usd") or 0.0


def identity(model):
    """Changes when the judge's prompts, schemas, code or model change."""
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


def judge_run(run, transcript, model, token, asker=ask, tries=3):
    """Both steps for one run, asking again when an answer fails its checks."""
    cost, problems = 0.0, []

    def checked(prompt, schema, check):
        nonlocal cost
        for _ in range(tries):
            answer, price = asker(prompt, schema, model, token)
            cost += price
            try:
                return check(answer)
            except BadAnswer as exc:
                problems.append(str(exc))
        raise agent_run.HarnessFailure("judge failed", "; ".join(problems))

    prompt, n_lines = code_prompt(transcript, run["events"], run["results"], run["report"])
    code = checked(prompt, CODE_SCHEMA, lambda a: check_code_answer(a, n_lines))
    report = {"alternatives": []}
    if code["alternatives"]:
        report = checked(
            report_prompt(run["report"], code["alternatives"]),
            REPORT_SCHEMA,
            lambda a: check_report_answer(a, code["alternatives"], run["report"]),
        )
    return {"code": code, "report": report, "cost_usd": cost, "problems": problems}


def save(path, answer):
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(answer, fh, indent=1, sort_keys=True)
    os.replace(path + ".tmp", path)
