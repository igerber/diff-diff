"""Tests the graders on each task's good and flawed example, where the right grade is known."""

import json
import os
import shutil

from model_eval import attempt, campaign, corpus, grade

NAME = "grader-test"


def create():
    """A run whose attempts are the example attempts of the tasks."""
    folder = campaign.folder_of(NAME)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    plan = []
    for task in sorted(os.listdir(attempt.TASKS)):
        clone, start = attempt.prepare_task(task)
        for number, kind in enumerate(("good", "flawed")):
            item = {
                "id": f"{task}-{number}",
                "task": task,
                "label": "X",
                "repeat": number,
                "round": 1,
            }
            source = os.path.join(attempt.TASKS, task, "key", kind)
            final = os.path.join(folder, "attempts", item["id"])
            target = os.path.join(attempt.LIVE, item["id"])  # outside the home folder
            shutil.rmtree(target, ignore_errors=True)
            os.makedirs(target)
            attempt.clone_copy(clone, os.path.join(target, "diff-diff"))
            patch = os.path.join(source, "diff.patch")
            if os.path.getsize(patch):
                corpus.git(os.path.join(target, "diff-diff"), "apply", "--whitespace=nowarn", patch)
            attempt.collect(target, clone, start)
            for name in attempt.RESULT_FILES:  # the example's own version wins
                if os.path.exists(os.path.join(source, name)):
                    shutil.copy(os.path.join(source, name), target)
            transcript(target)
            with open(os.path.join(target, "end.txt"), encoding="utf-8") as fh:
                end = fh.read().strip()
            campaign.write(target, "fact.json", {"end": end, "refused": False})
            os.makedirs(os.path.dirname(final), exist_ok=True)
            os.rename(target, final)
            plan.append(item)
    campaign.write(folder, "plan.json", plan)


def transcript(target):
    """The example's tool calls and answer, in the form of a session."""
    blocks = []
    with open(os.path.join(target, "commands.txt"), encoding="utf-8") as fh:
        for line in fh:
            name, _, data = line.rstrip("\n").partition("\t")
            if name:
                blocks.append({"type": "tool_use", "name": name, "input": data})
    with open(os.path.join(target, "answer.md"), encoding="utf-8") as fh:
        blocks.append({"type": "text", "text": fh.read()})
    with open(os.path.join(target, "transcript.jsonl"), "w", encoding="utf-8") as fh:
        for block in blocks:
            fh.write(json.dumps({"type": "assistant", "message": {"content": [block]}}) + "\n")


def compare():
    """Per task: checks graded as the author expected, and not."""
    rows, wrong = [], 0
    for task_id, result in sorted(grade.load(NAME).items()):
        kind = "good" if task_id.endswith("-0") else "flawed"
        expected = corpus.load(
            os.path.join(attempt.TASKS, result["task"], "key", kind, "expected.json")
        )
        off = [c for c, r in result["checks"].items() if r != expected[c]]
        wrong += len(off)
        rows.append({"task": result["task"], "example": kind, "checks": len(expected),
                     "off": len(off), "differed": len(result["differed"])})  # fmt: skip
    return rows, wrong
