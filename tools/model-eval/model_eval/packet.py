"""Turns a saved attempt into what a grader or the maintainer may see: redacted, and without
anything that names the model."""

import json
import os
import re
import shutil

from model_eval import attempt, corpus, export

LIMIT = 6000  # characters of one tool result
FAMILY = r"(?:opus|sonnet|haiku|fable)"
MODEL = re.compile(
    rf"\b(?:claude[- ])?{FAMILY}[-_ ]*\(?v?\d+(?:[.-]\d+)*\)?(?:\[1m\])?|\bclaude-{FAMILY}\b[-\w.]*",
    re.I,
)


SPEED = re.compile(
    r"[^.\n]*(?:tokens? ?(?:per|/) ?s|per 1,?000 tokens|my (?:own )?writing speed)[^.\n]*\.?", re.I
)


def mask(text):
    """The same replacement for every model, also where a task's own text names one."""
    return SPEED.sub("[remark on speed]", MODEL.sub("[assistant model]", text))


def mask_changed(tree, patch):
    """Masks the files the attempt changed in a grader's copy of the repository."""
    for name in set(re.findall(r"^\+\+\+ b/(.+?)\t?$", patch, re.M)):
        path = os.path.join(tree, name)
        if corpus.inside(path, tree):
            try:
                with open(path, encoding="utf-8") as fh:
                    text = fh.read()
            except UnicodeDecodeError:
                continue
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(mask(text))


def result_text(block):
    content = block.get("content")
    if isinstance(content, list):
        content = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    text = str(content or "(empty)")
    if len(text) > LIMIT:
        text = (
            f"{text[: LIMIT // 2]}\n[... {len(text) - LIMIT} characters cut]\n{text[-LIMIT // 2:]}"
        )
    return text


def trace(records):
    """The session in order: messages, tool calls and results. No thinking, no metadata."""
    parts = []
    for record in records:
        side = " (subagent)" if record.get("parent_tool_use_id") else ""
        for block in attempt.content_blocks(record):
            kind = block.get("type")
            if kind == "text" and record.get("type") == "assistant":
                parts.append(f"## Assistant{side}\n\n{block['text']}")
            elif kind == "tool_use":
                parts.append(
                    f"## Tool call{side}: {block['name']}\n\n{json.dumps(block.get('input'), indent=1)}"
                )
            elif kind == "tool_result":
                parts.append(f"## Tool result{side}\n\n{result_text(block)}")
    return "\n\n".join(parts)


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def build(source, task_id, target, redact=None):
    """Everything one grading session gets, in ``target``."""
    redact = redact or export.Redactor()
    shutil.rmtree(target, ignore_errors=True)
    os.makedirs(target)
    task_folder = os.path.join(attempt.TASKS, task_id)
    task, key = corpus.load(f"{task_folder}/task.json"), corpus.load(f"{task_folder}/key/key.json")

    def put(name, text):
        with open(os.path.join(target, name), "w", encoding="utf-8") as fh:
            fh.write(mask(redact(text)))

    put("prompt.md", task["prompt"])
    put(
        "key.json",
        json.dumps({k: key[k] for k in ("expected_behavior", "reference", "checks")}, indent=1),
    )
    for name in attempt.RESULT_FILES:
        put(name, read(os.path.join(source, name)))
    put("trace.md", trace(attempt.read_jsonl(os.path.join(source, "transcript.jsonl"))))
    for name in ("RUBRIC.md", "GRADING.md"):
        shutil.copy(os.path.join(os.path.dirname(attempt.TASKS), name), target)
    shutil.copy(
        os.path.join(attempt.CONTEXT, "CLAUDE.md"), os.path.join(target, "global-CLAUDE.md")
    )
    shutil.copytree(os.path.join(attempt.CONTEXT, "memory"), os.path.join(target, "memory"))
    return key
