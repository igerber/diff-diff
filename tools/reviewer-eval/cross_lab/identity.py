"""Hashes that say what a check or a review ran with."""

import hashlib
import json
import os

from cross_lab import contain, toolbox

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
# What can change a review or its record. A saved check counts only for these exact files.
HARNESS = (
    "tools/reviewer-eval/cross_lab",
    "tools/reviewer-eval/run_cross_lab.py",
    "tools/eval_core",
    "tools/reviewer-eval/adapters/corpus_loader.py",
    "tools/reviewer-eval/adapters/worktree.py",
    ".claude/scripts/openai_review.py",
    ".github/codex/prompts/pr_review.md",
)


def config():
    with open(os.path.join(HERE, "arms.json"), encoding="utf-8") as fh:
        return json.load(fh)


def arms():
    return config()["arms"]


def hosts(mode):
    return tuple(config()["programs"][mode]["hosts"])


def text_sha(value):
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def harness_files():
    found = []
    for name in HARNESS:
        path = os.path.join(REPO, name)
        if os.path.isfile(path):
            found.append(name)
            continue
        for folder, below, files in os.walk(path):
            below[:] = [d for d in below if d != "__pycache__"]
            found += [os.path.relpath(os.path.join(folder, f), REPO) for f in files
                      if not f.endswith(".pyc") and f != ".DS_Store"]  # fmt: skip
    return sorted(found)


def harness_sha():
    return text_sha({name: toolbox.sha(os.path.join(REPO, name)) for name in harness_files()})


def allowed(mode):
    return tuple(config()["programs"][mode].get("allow", ()))


def sandbox_sha(mode):
    """The sandbox rules, apart from the name of the review's folder and its port."""
    base = os.path.join(contain.ROOT, "live", "x")
    return text_sha(contain.profile(base, toolbox.tools(), 1, allowed(mode)))


def of_mode(mode):
    """All that a preflight result for this program depends on."""
    return {
        "harness": harness_sha(),
        "program": toolbox.checked(mode)["sha256"],
        "shared": toolbox.shared_sha(),
        "sandbox": sandbox_sha(mode),
        "hosts": sorted(hosts(mode)),
        "arms": [a for a in arms() if a["mode"] == mode],
    }
