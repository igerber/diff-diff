"""Grades attempts: scripts first, then two separate Codex sessions, and a third where they differ.

Each session sees one attempt only. Prints ids and counts, never what was graded.
"""

import collections
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

from model_eval import attempt, campaign, codex, corpus, export, packet

EFFORT = "high"
GATES = ("correctness", "rules", "scope")


def prompt(checks, extra=""):
    with open(os.path.join(codex.HARNESS, "prompts", "grade.md"), encoding="utf-8") as fh:
        text = fh.read()
    listed = ", ".join(f"`{c}`" for c in checks)
    return (
        text.replace("{PYTHON}", attempt.PYTHON)
        .replace("{CHECKS}", listed)
        .replace("{EXTRA}", extra)
    )


def scripts(source, task_id, place):
    """The command checks, on a copy of the attempt's clone.

    The attempt's code cannot change the key or the evidence. It could read them, because the hidden
    tests import it; an attempt does not know of them, so this is accepted.
    """
    task_folder = os.path.join(attempt.TASKS, task_id)
    key = corpus.load(os.path.join(task_folder, "key", "key.json"))
    shutil.rmtree(place, ignore_errors=True)
    os.makedirs(os.path.join(place, "attempt"))
    for name in attempt.RESULT_FILES:
        shutil.copy(os.path.join(source, name), os.path.join(place, "attempt"))
    shutil.copytree(os.path.join(task_folder, "key"), os.path.join(place, "key"))
    clone = os.path.join(place, "diff-diff")
    attempt.clone_copy(os.path.join(source, "diff-diff"), clone)
    return corpus.run_checks(
        clone, os.path.join(place, "key"), os.path.join(place, "attempt"), key["checks"],
        attempt.PYTHON, codex.sandbox(place, ("key", "attempt")),
    )  # fmt: skip


def one_grader(folder, wanted, number, extra=""):
    """``(results, doubts)`` of one session, checked for form; one retry."""
    path = os.path.join(folder, "grade.json")
    for _ in range(2):
        if os.path.exists(path):
            os.remove(path)
        codex.run(
            prompt(wanted, extra), folder, f"g{number}", timeout=1800, effort=EFFORT, confined=True
        )
        try:
            grade = corpus.load(path)
            results = {c["check_id"]: c for c in grade["checks"]}
            if set(results) == set(wanted) and all(
                c["result"] in ("pass", "fail") for c in results.values()
            ):
                return results, grade.get("doubts") or []
        except (OSError, ValueError, KeyError, TypeError):
            pass
    raise RuntimeError("no valid grade after two tries")


def grade(name, item, fact, work, redact):
    if fact["end"] == "timeout" or fact["refused"]:
        # It fails all three gates, also one that this task has no check for.
        why = "refusal" if fact["refused"] else "timeout"
        return {"id": item["id"], "ended": why, "checks": {g: "fail" for g in GATES}, "gate": {g: g for g in GATES},
                "judged": 0, "differed": [], "doubts": []}  # fmt: skip
    source = os.path.join(campaign.folder_of(name), "attempts", item["id"])
    key = corpus.load(os.path.join(attempt.TASKS, item["task"], "key", "key.json"))
    gate = {c["id"]: c["gate"] for c in key["checks"]}
    place = os.path.join(work, item["id"])
    done = scripts(source, item["task"], os.path.join(place, "scripts"))
    broken = [c for c, r in done.items() if r not in ("pass", "fail")]
    if broken:
        raise RuntimeError(f"{len(broken)} broken check scripts")
    wanted = [c for c in gate if c not in done]
    grades = []

    def folder_for(number):
        # A folder of its own, so that no session can find another one's grade.
        folder = os.path.join(place, f"grader{number}", "packet")
        packet.build(source, item["task"], folder, redact)
        attempt.clone_copy(os.path.join(source, "diff-diff"), os.path.join(folder, "tree"))
        shutil.rmtree(os.path.join(folder, "tree", ".git"))
        packet.mask_changed(
            os.path.join(folder, "tree"), packet.read(os.path.join(source, "diff.patch"))
        )
        campaign.write(folder, "command-results.json", done)
        return folder

    if not wanted:  # scripts decided everything
        return {"id": item["id"], "ended": fact["end"], "checks": done, "gate": gate,
                "judged": 0, "differed": [], "doubts": [], "detail": []}  # fmt: skip
    with ThreadPoolExecutor(2) as pool:
        grades = list(pool.map(lambda n: one_grader(folder_for(n), wanted, n), (1, 2)))
    (first, doubts1), (second, doubts2) = grades
    differed = [c for c in wanted if first[c]["result"] != second[c]["result"]]
    final = {**done, **{c: first[c]["result"] for c in wanted}}
    third = {}
    if differed:
        views = "\n".join(
            f"- `{c}`: one grader said {first[c]['result']} ({first[c]['reason']}); "
            f"another said {second[c]['result']} ({second[c]['reason']})" for c in differed
        )  # fmt: skip
        extra = f"Two graders differed on these checks. Decide each one yourself:\n{views}\n"
        third, _ = one_grader(folder_for(3), differed, 3, extra)
        final.update({c: third[c]["result"] for c in differed})
    return {"id": item["id"], "ended": fact["end"], "checks": final, "gate": gate,
            "judged": len(wanted), "differed": differed, "doubts": doubts1 + doubts2,
            "detail": [first, second, third]}  # fmt: skip


def key_version(task_id):
    return corpus.tree_hash(os.path.join(attempt.TASKS, task_id, "key"))[:16]


def current(one, versions):
    """The grade was made with the checks and the shared instructions as they are now."""
    now = campaign.shared()
    return one.get("key") == versions[one["task"]] and one.get("shared", now) == now


def execute(name, parallel=4, say=print):
    """Grades what is not graded yet; returns counts."""
    folder = campaign.folder_of(name)
    plan, facts = corpus.load(os.path.join(folder, "plan.json")), campaign.finished(folder)
    grades = os.path.join(folder, "grades")
    os.makedirs(grades, exist_ok=True)
    versions, old = {p["task"]: key_version(p["task"]) for p in plan}, load(name)
    # A grade made with an earlier version of the task's checks is made again.
    todo = [p for p in plan if p["id"] in facts
            and (p["id"] not in old or not current(old[p["id"]], versions))]  # fmt: skip
    work = os.path.join(codex.GRADING, name)
    os.makedirs(work, exist_ok=True)
    redact, failed = export.Redactor(), []

    def one(item):
        try:
            result = grade(name, item, facts[item["id"]], work, redact)
            campaign.write(
                grades,
                f"{item['id']}.json",
                {
                    **result,
                    "task": item["task"],
                    "key": versions[item["task"]],
                    "shared": campaign.shared(),
                },
            )
            say(
                f"graded {item['task']}: {result['judged']} judged, {len(result['differed'])} differed"
            )
        except Exception as exc:  # one attempt must not stop the others
            failed.append(item["id"])
            say(f"{item['task']}: not graded, {type(exc).__name__}: {exc}"[:200])
        finally:
            shutil.rmtree(os.path.join(work, item["id"]), ignore_errors=True)

    with codex.session_home(work), ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, todo))
    return {**summary(name), "failed": len(failed)}


def load(name):
    folder = os.path.join(campaign.folder_of(name), "grades")
    return {
        n[:-5]: corpus.load(os.path.join(folder, n))
        for n in os.listdir(folder)
        if n.endswith(".json")
    }


def gates(grade):
    """``{gate: passed all of its checks}`` for the gates this task has checks for."""
    found = {}
    for check, result in grade["checks"].items():
        gate = grade["gate"][check]
        found[gate] = found.get(gate, True) and result == "pass"
    return found


def summary(name):
    grades = load(name).values()
    judged, differed = sum(g["judged"] for g in grades), sum(len(g["differed"]) for g in grades)
    passed = collections.Counter(k for g in grades for k, ok in gates(g).items() if ok)
    total = collections.Counter(k for g in grades for k in gates(g))
    return {
        "graded": len(grades), "judged": judged, "differed": differed,
        "disagreement": round(differed / judged, 3) if judged else 0.0,
        "pass_rates": {k: f"{passed[k]}/{total[k]}" for k in sorted(total)},
        "doubts": sum(bool(g["doubts"]) for g in grades),
    }  # fmt: skip
