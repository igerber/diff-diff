"""Has Codex write each task, checks it, has a second session review it, returns it if needed.

Prints ids, stages and counts only. What is wrong with a task stays in ``status/``.
"""

import argparse
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

from model_eval import codex, corpus

PROMPTS = os.path.join(codex.HARNESS, "prompts")
WRAP = ("codex", "sandbox", "-P", "contained", "--")
MAX_RETURNS = 2
_lock = threading.Lock()


def prompt(name, **values):
    parts = []
    for part in ("author_common.md", name):
        with open(os.path.join(PROMPTS, part), encoding="utf-8") as fh:
            parts.append(fh.read())
    text = "\n".join(parts)
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text


def say(text):
    with _lock:
        print(text, flush=True)


def problems_of(folder, task_id):
    task = os.path.join(folder, "tasks", task_id)
    python = os.path.join(folder, "env", "bin", "python")
    found = corpus.shape_problems(task)
    if not found:
        # The real repository: tasks name real hashes, the author's copy has rewritten ones.
        repo = os.path.dirname(os.path.dirname(codex.HARNESS))
        found = corpus.run_problems(repo, task, python, WRAP)
    return found


def write_task(folder, task_id):
    """Returns the number of times the task went back, or None when it has to be replaced."""
    history, extra = [], ""
    for attempt in range(MAX_RETURNS + 1):
        try:
            last, seconds = codex.run(
                prompt("author_task.md", ID=task_id, EXTRA=extra),
                folder,
                f"{task_id}.write{attempt}",
            )
            problems = [last] if last.lower().startswith("cannot") else []
            problems = problems or problems_of(folder, task_id)
            stage = "check"
            if not problems:
                stage = "review"
                review = os.path.join(folder, "reviews", f"{task_id}.json")
                if os.path.exists(review):
                    os.remove(review)
                codex.run(
                    prompt("author_review.md", ID=task_id), folder, f"{task_id}.review{attempt}"
                )
                result = corpus.load(review)
                problems = result["problems"] if result["verdict"] != "ok" else []
        except Exception as exc:  # a fault of one task must not stop the others
            stage, problems, seconds = "fault", [f"{type(exc).__name__}: {exc}"], 0
        history.append({"attempt": attempt, "stage": stage, "problems": problems})
        with open(os.path.join(folder, "status", f"{task_id}.json"), "w") as fh:
            json.dump(history, fh, indent=1)
        say(f"{task_id} attempt {attempt}: {stage}, {len(problems)} problems, wrote in {seconds}s")
        if not problems:
            return attempt
        listed = "\n".join(f"- {p}" for p in problems)
        extra = (
            "A version of it exists and came back. Correct it, and keep what is fine. If you "
            f"disagree with a point, say why in `tasks/{task_id}/key/notes.md`. The problems:\n{listed}\n"
        )
    return None


def main(folder, ids=None, parallel=5):
    for name in ("status", "reviews", "tasks", "work"):
        os.makedirs(os.path.join(folder, name), exist_ok=True)
    if not ids:
        ids = [t["id"] for t in corpus.load(os.path.join(folder, "plan", "public.json"))]
    with codex.session_home(folder), ThreadPoolExecutor(parallel) as pool:
        returns = dict(zip(ids, pool.map(lambda i: write_task(folder, i), ids)))
    shutil.rmtree(os.path.join(folder, "work"), ignore_errors=True)
    say(json.dumps({"returns": returns, "replace": [i for i, r in returns.items() if r is None]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="authoring folder: an export with plan/public.json and env/")
    parser.add_argument("ids", nargs="*", help="only these tasks")
    args = parser.parse_args()
    main(args.folder, args.ids)
