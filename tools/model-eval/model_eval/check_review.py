"""Has Codex rule on the checks that a calibration put in doubt. Prints ids and counts only.

A check is looked at when graders differed on it or doubted it, or when every attempt failed it.
The corrected keys are written to a folder; ``accept`` puts them into the corpus. Two rounds at
most: after the second, the third grader's decision stands.
"""

import collections
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

from model_eval import attempt, campaign, codex, corpus, export, grade, packet

RULINGS = {"keep", "change", "remove"}
ROUNDS = 2


def folder_for(name, number):
    return os.path.join(
        campaign.folder_of(name), "check-review" + (f"-{number}" if number > 1 else "")
    )


def earlier(name, number):
    """The checks ruled on before round ``number``."""
    ruled = set()
    for folder in (folder_for(name, n) for n in range(1, number)):
        for task in os.listdir(folder) if os.path.isdir(folder) else []:
            path = os.path.join(folder, task, "rulings.json")
            rulings = corpus.load(path)["rulings"] if os.path.exists(path) else []
            ruled |= {(task, r["check_id"]) for r in rulings}
    return ruled


def has_results(one):
    """A timeout or a refusal fails its gates and has no results per check."""
    return one["ended"] not in ("timeout", "refusal")


def unruled(name):
    """The checks that every attempt failed and Codex has not ruled on."""
    results = collections.defaultdict(set)
    for one in grade.load(name).values():
        if has_results(one):
            for check, result in one["checks"].items():
                results[one["task"], check].add(result)
    ruled = earlier(name, ROUNDS + 1)
    return sorted(k for k, seen in results.items() if seen == {"fail"} and k not in ruled)


def waiting(name):
    """The review rounds whose changes are not in the corpus yet."""
    folders = (folder_for(name, n) for n in range(1, ROUNDS + 1))
    return [f for f in folders if os.path.isdir(f) and not os.path.exists(f"{f}/accepted.json")]


def listed(name, number=1):
    """``{task: {check: reasons}}``. That all attempts failed a check is looked at once only."""
    ruled = earlier(name, number)
    found, results = collections.defaultdict(dict), collections.defaultdict(list)
    for one in grade.load(name).values():
        for check in one["differed"]:
            found[one["task"]].setdefault(check, set()).add("graders differed")
        for doubt in one["doubts"]:
            for check in one["checks"]:
                if check in str(doubt):
                    found[one["task"]].setdefault(check, set()).add("a grader doubted it")
        for check, result in one["checks"].items() if has_results(one) else ():
            results[one["task"], check].append(result)
    for (task, check), seen in results.items():
        if set(seen) == {"fail"} and (task, check) not in ruled:
            found[task].setdefault(check, set()).add("every attempt failed it")
    return {t: {c: sorted(r) for c, r in checks.items()} for t, checks in sorted(found.items())}


def key_problems(before, after, checks, rulings):
    """What the review changed although it may not, or left undone."""
    old, new = ({c["id"]: c for c in k["checks"]} for k in (before, after))
    ruled = {r["check_id"]: r["ruling"] for r in rulings}
    problems = [] if set(ruled) == set(checks) else ["the rulings do not cover the listed checks"]
    if not set(ruled.values()) <= RULINGS:
        problems.append("unknown ruling")
    problems += [f"new check {i}" for i in set(new) - set(old)]
    for check, was in old.items():
        ruling = ruled.get(check, "keep")
        if (check not in new) != (ruling == "remove"):
            problems.append(f"{check}: ruling and key disagree on removal")
        elif check in new and new[check]["gate"] != was["gate"]:
            problems.append(f"{check}: gate changed")
        elif check in new and ruling == "keep" and new[check] != was:
            problems.append(f"{check}: changed without a ruling")
    for field in set(before) | set(after):
        if field not in ("checks", "reference") and before.get(field) != after.get(field):
            problems.append(f"{field} changed")
    return problems


def file_problems(old, new, before, after, checks, rulings):
    """Files that changed and that no ruling covers. A script may change with its own check only."""

    def files(folder):
        return {
            os.path.relpath(os.path.join(r, n), folder) for r, _, ns in os.walk(folder) for n in ns
        }

    def content(folder, name):
        path = os.path.join(folder, name)
        if os.path.islink(path) or not os.path.isfile(path):
            return None
        with open(path, "rb") as fh:
            return fh.read()

    open_checks = {r["check_id"] for r in rulings if r["ruling"] != "keep"} & set(checks)
    allowed = {"key/key.json", "key/good/expected.json", "key/flawed/expected.json"}
    commands = [(c["id"], c.get("command") or "") for k in (before, after) for c in k["checks"]]
    problems = []
    for name in sorted(files(old) | files(new)):
        if name in allowed or content(old, name) == content(new, name) is not None:
            continue
        users = {i for i, command in commands if os.path.basename(name) in command}
        if not name.startswith("key/checks/") or not users or not users <= open_checks:
            problems.append(f"{name}: changed without a ruling")
    return problems


def problems_of(place, task_id, checks):
    task = os.path.join(place, "tasks", task_id)
    original = os.path.join(attempt.TASKS, task_id)
    try:
        rulings = corpus.load(os.path.join(place, "rulings.json"))["rulings"]
        keys = [corpus.load(os.path.join(f, "key", "key.json")) for f in (original, task)]
        found = key_problems(*keys, checks, rulings)
        found += file_problems(original, task, *keys, checks, rulings)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"rulings.json or key.json unreadable: {type(exc).__name__}"]
    found = found or corpus.shape_problems(task)
    return found or corpus.run_problems(attempt.REPO, task, attempt.PYTHON, codex.sandbox(place))


def review(name, task_id, checks, place, redact):
    shutil.rmtree(place, ignore_errors=True)
    os.makedirs(os.path.join(place, "attempts"))
    shutil.copytree(os.path.join(attempt.TASKS, task_id), os.path.join(place, "tasks", task_id))
    campaign.write(place, "listed.json", checks)
    for name_ in ("RUBRIC.md", "GRADING.md"):
        shutil.copy(os.path.join(os.path.dirname(attempt.TASKS), name_), place)
    grades = sorted(i for i, g in grade.load(name).items() if g["task"] == task_id)
    for number, one in enumerate(grades, 1):
        source = os.path.join(campaign.folder_of(name), "attempts", one)
        folder = os.path.join(place, "attempts", str(number))
        packet.build(source, task_id, folder, redact)
        tree = os.path.join(folder, "tree")
        attempt.clone_copy(os.path.join(source, "diff-diff"), tree)
        shutil.rmtree(os.path.join(tree, ".git"))
        packet.mask_changed(tree, packet.read(os.path.join(source, "diff.patch")))
        graded = grade.load(name)[one]
        campaign.write(folder, "grades.json", {k: graded.get(k) for k in ("checks", "differed", "doubts", "detail")})  # fmt: skip
    with open(os.path.join(codex.HARNESS, "prompts", "check_review.md"), encoding="utf-8") as fh:
        text = fh.read().replace("{ID}", task_id).replace("{PYTHON}", attempt.PYTHON)
    problems = []
    for number in range(3):
        extra = "\n\nYour version has these faults. Correct them:\n" + "\n".join(problems)
        codex.run(text + (extra if problems else ""), place, f"r{number}", confined=True)
        problems = problems_of(place, task_id, checks)
        if not problems:
            return corpus.load(os.path.join(place, "rulings.json"))
    raise RuntimeError(f"{len(problems)} faults left: {problems[0][:80]}")


def execute(name, parallel=5, say=print, number=1):
    """Writes ``TASK/`` in the round's folder for every task with a listed check."""
    work = os.path.join(codex.GRADING, f"{name}-checks")
    target = folder_for(name, number)
    os.makedirs(work, exist_ok=True)
    redact, tasks, failed = export.Redactor(), listed(name, number), []

    def one(task_id):
        place, kept = os.path.join(work, task_id), os.path.join(target, task_id)
        if os.path.exists(kept):
            return
        try:
            result = review(name, task_id, tasks[task_id], place, redact)
            shutil.rmtree(kept + ".part", ignore_errors=True)
            shutil.copytree(
                os.path.join(place, "tasks", task_id), os.path.join(kept + ".part", task_id)
            )
            campaign.write(kept + ".part", "rulings.json", result)
            os.rename(kept + ".part", kept)  # whole, or not there
            counts = collections.Counter(r["ruling"] for r in result["rulings"])
            say(f"{task_id}: {dict(counts)}, also named {len(result.get('also') or [])}")
            shutil.rmtree(place)
        except Exception as exc:  # one task must not stop the others
            failed.append(task_id)
            say(f"{task_id}: not settled, {type(exc).__name__}: {exc}"[:200])

    say(json.dumps({t: sorted(c) for t, c in tasks.items()}))
    with codex.session_home(work), ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, tasks))
    return {"tasks": len(tasks), "failed": failed}


def accept(name, number=1):
    """Puts the corrected keys into the corpus and freezes it again; returns the changed tasks."""
    source, tasks = folder_for(name, number), attempt.TASKS
    missing = [t for t in listed(name, number)
               if not os.path.exists(os.path.join(source, t, "rulings.json"))]  # fmt: skip
    if missing:
        raise SystemExit(f"not reviewed yet: {', '.join(missing)}")
    manifest = corpus.load(os.path.join(codex.HARNESS, "manifest.json"))
    whole, marker = os.path.dirname(tasks), os.path.join(source, "accepted.json")
    if os.path.exists(marker):
        return corpus.load(marker)
    before = os.path.join(source, "corpus-before")
    if corpus.tree_hash(whole) == manifest["set_sha256"]:
        if not os.path.exists(before):
            shutil.rmtree(before + ".part", ignore_errors=True)
            shutil.copytree(whole, before + ".part")
            os.rename(before + ".part", before)
    elif not os.path.exists(before) or corpus.tree_hash(before) != manifest["set_sha256"]:
        raise SystemExit("corpus/ differs from the manifest")
    # Otherwise an earlier call was interrupted; the same replacements are made again.
    changed = []
    for task in sorted(os.listdir(source)):
        path = os.path.join(source, task, "rulings.json")
        if not os.path.exists(path):
            continue
        if any(r["ruling"] != "keep" for r in corpus.load(path)["rulings"]):
            shutil.rmtree(os.path.join(tasks, task), ignore_errors=True)
            shutil.copytree(os.path.join(source, task, task), os.path.join(tasks, task))
            changed.append(task)
    for task in manifest["tasks"]:
        task["sha256"] = corpus.tree_hash(os.path.join(tasks, task["id"]))
    manifest["set_sha256"] = corpus.tree_hash(whole)
    campaign.write(codex.HARNESS, "manifest.json", manifest)
    campaign.write(source, "accepted.json", changed)
    return changed
