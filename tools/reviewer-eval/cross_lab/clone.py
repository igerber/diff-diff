"""A case as a new repository with two commits, the base and the change, and nothing else.

The reviewer cannot find the answer key in it: not in the files, not in older history, not in
other branches. ``leaks`` looks for the key's own words; it cannot find a paraphrase.
"""

import dataclasses
import json
import os
import re
import shutil
import subprocess
import tempfile

from adapters import worktree

from cross_lab import contain, identity

# These hold answer keys, or quote reviews of cases.
REMOVED = re.compile(r"tools/reviewer-eval/|tests/fixtures/codex_stderr_")
# agy adds these to its instructions, and has no setting against it.
INSTRUCTIONS = re.compile(r"(.*/)?((AGENTS|GEMINI)\.md|\.agents/.*|\.gemini/.*)$", re.I)
RUN = 12  # this many words of the key in a row are a leak
WHO = {
    f"GIT_{role}_{name}": value
    for role in ("AUTHOR", "COMMITTER")
    for name, value in (
        ("NAME", "Developer"),
        ("EMAIL", "developer@example.com"),
        ("DATE", "2026-01-01T12:00:00+0000"),
    )
}


@dataclasses.dataclass
class Clone:
    path: str
    diff: str  # as production makes it, with five lines of context
    names: str  # `git diff --name-status`


def git(folder, *args, index=None, text=True):
    """Git without the settings of this account, which could change a diff or run a hook."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(WHO, GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
    if index:
        env["GIT_INDEX_FILE"] = index
    done = subprocess.run(
        # No cleanup in the background: it would still write while the folder is deleted.
        ["git", "-C", folder, "-c", "gc.auto=0", "-c", "maintenance.auto=false", *args],
        capture_output=True,
        env=env,
        text=text,
        encoding="utf-8" if text else None,
        errors="surrogateescape" if text else None,
    )
    if done.returncode:
        error = done.stderr if text else done.stderr.decode("utf-8", "replace")
        raise contain.Refused(f"git {args[0]} failed: {error.strip()[-400:]}")
    return done.stdout


def _commit(repo, message):
    git(repo, "add", "--all", "--force")
    git(repo, "commit", "--quiet", "--allow-empty", "--no-verify", "-m", message)


def _files(source, revision, target):
    """Put the files of a commit in ``target``, without touching ``source``."""
    with tempfile.TemporaryDirectory() as place:
        index = os.path.join(place, "index")
        git(source, "read-tree", revision, index=index)
        git(source, "checkout-index", "--all", "--force", f"--prefix={target}/", index=index)


def _empty(repo):
    for name in os.listdir(repo):
        if name != ".git":
            path = os.path.join(repo, name)
            (
                shutil.rmtree(path)
                if os.path.isdir(path) and not os.path.islink(path)
                else os.unlink(path)
            )


def _without_removed(repo):
    """Delete the removed files with their folders, whose names can be case ids."""
    for here, below, files in os.walk(repo, topdown=False):
        if ".git" in os.path.relpath(here, repo).split(os.sep):
            continue
        for name in files:
            path = os.path.join(here, name)
            if REMOVED.match(os.path.relpath(path, repo)):
                os.unlink(path)
        if here != repo and not os.listdir(here):
            os.rmdir(here)


def _empty_folders(repo):
    """Git does not show these, and a reviewer would see them."""
    return [here for here, below, files in os.walk(repo)
            if not below and not files and not here.startswith(os.path.join(repo, ".git"))]  # fmt: skip


def _diff(repo, base, change):
    options = ("diff", "--abbrev=8", "--no-ext-diff", "--no-textconv")
    return (
        git(repo, *options, "--unified=5", base, change),
        git(repo, *options, "--name-status", base, change),
    )


def _tree(repo, revision, skip=()):
    """``{path: mode and content hash}`` without the removed files and those in ``skip``."""
    found = {}
    for line in git(repo, "ls-tree", "-r", "-z", revision).split("\0"):
        if line:
            facts, path = line.split("\t", 1)
            if not REMOVED.match(path) and path not in skip:
                found[path] = facts
    return found


def _original(case, source, place):
    """The complete base and change of a case, as two commits in ``place``."""
    fixture = case.fixture
    base = git(source, "rev-parse", "--verify", f"{fixture['base_sha']}^{{commit}}").strip()
    git(place, "init", "--quiet", "--template=", "-b", "main")
    _files(source, base, place)
    _commit(place, "Base")
    if fixture["kind"] == "stored_patch":
        try:
            patch = worktree._resolve_patch_path(
                case.id, fixture["_case_dir"], fixture.get("patch")
            )
        except worktree.MaterializeError as exc:
            raise contain.Refused(str(exc)) from None
        git(place, "apply", "--whitespace=nowarn", os.path.abspath(patch))
    elif fixture["kind"] == "git_range":
        head = git(source, "rev-parse", "--verify", f"{fixture['head_sha']}^{{commit}}").strip()
        _empty(place)
        _files(source, head, place)
    else:
        raise contain.Refused(f"{case.id}: this harness has no {fixture['kind']} cases")
    _commit(place, "Change")
    made = _diff(place, "HEAD~1", "HEAD")
    if fixture["kind"] == "git_range" and made != _diff(source, base, head):
        raise contain.Refused(f"{case.id}: the copy does not show the original change")
    return made


def build(case, target, source=identity.REPO, extra=None):
    """Make the repository in the empty folder ``target``; ``extra`` files go in both commits."""
    extra = extra or {}
    with tempfile.TemporaryDirectory(prefix="ddr-") as place:
        diff, names = _original(case, source, place)
        touched = [p for line in names.splitlines() for p in line.split("\t")[1:]]
        if not touched:
            raise contain.Refused(f"{case.id}: the change is empty")
        for path in touched:
            if REMOVED.match(path) or path in extra:
                raise contain.Refused(f"{case.id}: the change touches {path}, which is replaced")
        git(target, "init", "--quiet", "--template=", "-b", "main")
        for revision, message in (("HEAD~1", "Base"), ("HEAD", "Change")):
            _empty(target)
            _files(place, revision, target)
            _without_removed(target)
            for path in git(place, "ls-tree", "-r", "-z", "--name-only", revision).split("\0"):
                if INSTRUCTIONS.match(path):
                    raise contain.Refused(f"{case.id}: {path} would instruct some reviewers only")
            for path, content in extra.items():
                full = os.path.join(target, path)
                if os.path.realpath(os.path.dirname(full)) != os.path.normpath(
                    os.path.join(os.path.realpath(target), os.path.dirname(path))
                ):
                    raise contain.Refused(f"{case.id}: {path} is behind a link")
                os.makedirs(os.path.dirname(full), exist_ok=True)
                if os.path.lexists(full):
                    os.unlink(full)  # it can be a link to a file elsewhere
                with open(full, "x", encoding="utf-8") as fh:
                    fh.write(content)
            if message == "Change":
                git(target, "switch", "--quiet", "-c", "change")
            _commit(target, message)
        for revision in ("HEAD~1", "HEAD"):
            if _tree(place, revision, extra) != _tree(target, revision, extra):
                raise contain.Refused(f"{case.id}: the clone has other files than the original")
    if _diff(target, "main", "change") != (diff, names):
        raise contain.Refused(f"{case.id}: the clone does not show the original change")
    if git(target, "status", "--porcelain", "--ignored") or _empty_folders(target):
        raise contain.Refused(f"{case.id}: the files on disk are not those of the commit")
    everything = git(target, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)")
    reachable = {
        o.split(" ", 1)[0] for o in git(target, "rev-list", "--objects", "--all").splitlines()
    }
    if set(everything.split()) != reachable or git(target, "remote"):
        raise contain.Refused(f"{case.id}: the clone holds more than its two commits")
    return Clone(target, diff, names)


CHECKS = os.path.join(identity.HERE, "checks")
PUBLIC = re.compile(r"(https://github\.com/|git@github\.com:)igerber/diff-diff(\.git)?/?")


def require_current_main(source=identity.REPO):
    """Refuse when `origin/main` here is not GitHub's main, asked without this repository's settings."""
    real = git("/", "ls-remote", "https://github.com/igerber/diff-diff.git", "refs/heads/main").split()
    here = git(source, "rev-parse", "refs/remotes/origin/main").strip()
    if not real or real[0] != here:
        raise contain.Refused("origin/main is not GitHub's main; run `git fetch origin` first")


def require_public(case, source=identity.REPO):
    """Refuse a case with a commit that is not on GitHub's main, or with uncommitted files.

    The corpus itself has to be as on that main. The harness's own two check cases need not be."""
    try:
        origin = git(source, "config", "--get", "remote.origin.url").strip()
    except contain.Refused:
        origin = "nowhere"
    if not PUBLIC.fullmatch(origin):  # else its main says nothing about what is public
        raise contain.Refused("origin is not the public repository")
    for name in ("base_sha", "head_sha"):
        revision = case.fixture.get(name)
        if revision:
            try:
                git(source, "merge-base", "--is-ancestor", revision, "refs/remotes/origin/main")
            except contain.Refused:
                raise contain.Refused(f"{case.id}: {name} is not on origin/main") from None
    folder = os.path.realpath(case.fixture["_case_dir"])
    try:
        changed = git(source, "status", "--porcelain", "--ignored", "--", folder)
        if not folder.startswith(CHECKS + os.sep):
            changed += git(source, "diff", "--name-only", "refs/remotes/origin/main", "--", folder)
    except contain.Refused:
        changed = "outside the repository"
    if changed:
        raise contain.Refused(f"{case.id}: its files are not as published")


# --------------------------------------------------------------------------- #
# The leak search
# --------------------------------------------------------------------------- #


def _words(text):
    return " ".join(re.findall(r"[a-z0-9_]+", text.lower()))


def _texts(value):
    if isinstance(value, dict):
        for one in value.values():
            yield from _texts(one)
    elif isinstance(value, (list, tuple)):
        for one in value:
            yield from _texts(one)
    elif isinstance(value, str):
        yield value


def needles(case):
    """``(ids, runs of words)`` that only the answer key should hold."""
    with open(os.path.join(case.fixture["_case_dir"], "case.json"), encoding="utf-8") as fh:
        key = json.load(fh)
    key.pop("fixture", None)  # what the reviewer may know: the change itself
    runs = set()
    for text in _texts(key):
        words = _words(text).split()
        runs |= {" ".join(words[i : i + RUN]) for i in range(len(words) - RUN + 1)}
    return {case.id, *(b.id for b in case.ground_truth)}, runs


def leaks(case, clone, prompt):
    """Where the key's words appear: ``[(place, words)]``."""
    ids, runs = needles(case)
    found = []

    def look(place, text):
        low = text.lower()
        found.extend((place, one) for one in ids if one.lower() in low)
        if runs:
            words = _words(text)
            found.extend((place, one) for one in runs if one in words)

    look("the prompt", prompt)
    changed = {p for line in clone.names.splitlines() for p in line.split("\t")[1:]}
    for path in _tree(clone.path, "change"):
        look(f"name of {path}", path)
        full = os.path.join(clone.path, path)
        if os.path.isfile(full) and not os.path.islink(full):
            with open(full, "rb") as fh:
                look(path, fh.read().decode("utf-8", "replace"))
    for path in changed & set(_tree(clone.path, "main")):
        text = git(clone.path, "show", f"main:{path}", text=False).decode("utf-8", "replace")
        look(f"{path} before the change", text)
    return found
