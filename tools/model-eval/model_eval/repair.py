"""Repairs written tasks: one reviewer and one author per task, both kept for all rounds.

The reviewer lists everything first; only blocking problems send a task back. Prints ids, stages
and counts only.
"""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

from model_eval import author, codex, corpus

ROUNDS = 2
WEIGHTS = {"blocking", "minor"}

VERIFY = """The author answered: read `repair/{ID}.answers.md` and the task as it is now. Check, by running it,
that each blocking problem is settled, that the task is still meant to be run and scored, and that the changes broke nothing else. Judge the author's
objections on their evidence. Same meaning of `blocking` as before. If you now see a blocking problem that
you missed earlier, list it too, and mark it `"late": true`. Do not raise the bar.
Write `repair/{ID}.{N}.json` in the same form, with only what is still open. End with one line: `done`."""

AGAIN = """The reviewer checked your repair. What is still open is in `repair/{ID}.{N}.json`. Same rules as before:
settle the blocking ones with the smallest change, and add your answers to `repair/{ID}.answers.md`.
End with one line: `done` or `cannot: <reason>`."""

MECHANICAL = """The automatic checks fail on your version. Fix this, then end with the same one line:
{LIST}"""


def fill(text, task_id, number=0):
    return text.replace("{ID}", task_id).replace("{N}", str(number))


def session_of(folder, name):
    with open(os.path.join(folder, "logs", f"{name}.log"), encoding="utf-8") as fh:
        return re.search(r"^session id: (\S+)", fh.read(), re.M).group(1)


def verdict(folder, task_id, number):
    problems = corpus.load(os.path.join(folder, "repair", f"{task_id}.{number}.json"))["problems"]
    if any(p["weight"] not in WEIGHTS for p in problems):
        raise ValueError("unknown weight")
    return [p for p in problems if p["weight"] == "blocking"], len(problems)


def repair(folder, task_id):
    """The rounds the task needed, or None when it is not settled."""
    try:
        first = f"{task_id}.rr0"
        codex.run(author.prompt("repair_review.md", ID=task_id), folder, first)
        reviewer, writer = session_of(folder, first), None
        blocking, total = verdict(folder, task_id, 0)
        author.say(f"{task_id} full review: {len(blocking)} blocking of {total}")
        for number in range(1, ROUNDS + 1):
            if not blocking:
                return number - 1
            name = f"{task_id}.rw{number}"
            if writer is None:
                last, _ = codex.run(author.prompt("repair_write.md", ID=task_id), folder, name)
                writer = session_of(folder, name)
            else:
                text = fill(AGAIN, task_id, number - 1)
                last, _ = codex.run(text, folder, name, resume=writer)
            if last.lower().startswith("cannot"):
                author.say(f"{task_id} round {number}: author cannot")
                return None
            failed = author.problems_of(folder, task_id)
            if failed:
                text = MECHANICAL.replace("{LIST}", "\n".join(f"- {p}" for p in failed))
                codex.run(text, folder, name + "m", resume=writer)
                failed = author.problems_of(folder, task_id)
            if failed:
                author.say(f"{task_id} round {number}: {len(failed)} automatic checks fail")
                return None
            text = fill(VERIFY, task_id, number)
            codex.run(text, folder, f"{task_id}.rr{number}", resume=reviewer)
            blocking, total = verdict(folder, task_id, number)
            late = sum(bool(p.get("late")) for p in blocking)
            author.say(
                f"{task_id} round {number}: {len(blocking)} blocking of {total}, {late} seen late"
            )
        # An untouched task passed no automatic check here; the caller runs them for the whole set.
        return ROUNDS if not blocking else None
    except Exception as exc:  # a fault of one task must not stop the others
        author.say(f"{task_id} fault: {type(exc).__name__}")
        return None


def main(folder, ids=None, parallel=5):
    for name in ("repair", "work"):
        os.makedirs(os.path.join(folder, name), exist_ok=True)
    with open(os.path.join(author.PROMPTS, "author_task.md"), encoding="utf-8") as fh:
        text = fh.read()
    with open(os.path.join(folder, "format.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    ids = ids or [t["id"] for t in corpus.load(os.path.join(folder, "plan", "public.json"))]
    with codex.session_home(folder), ThreadPoolExecutor(parallel) as pool:
        rounds = dict(zip(ids, pool.map(lambda i: repair(folder, i), ids)))
    author.say(json.dumps({"rounds": rounds, "open": [i for i, r in rounds.items() if r is None]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="authoring folder: an export with plan/public.json and env/")
    parser.add_argument("ids", nargs="*", help="only these tasks")
    args = parser.parse_args()
    main(args.folder, args.ids)
