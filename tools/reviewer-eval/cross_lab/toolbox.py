"""The programs a review runs, copied to one folder with their hashes.

A run uses these copies, so an update on the machine changes nothing. ``setup`` starts each one
inside the sandbox, which shows that none needs a closed folder.
"""

import functools
import glob
import hashlib
import json
import os
import shutil
import subprocess

from cross_lab import contain

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS = os.path.join(HERE, "requirements.txt")
PYTHON = "3.11"
# Where each reviewer program starts, relative to the tools folder.
PROGRAMS = {
    "codex": "codex/bin/codex",
    "claude": "claude.app/Contents/MacOS/claude",
    "agy": "agy/agy",
}
# Other programs that it starts from its own folder; part of its hash.
HELPERS = {"codex": ("codex/bin/codex-code-mode-host",)}
# What the shell commands of every reviewer use, and `gh` for stage A.
SHARED = ("bin", "env", "python", "check")
# These say which macOS and which of Apple's tools, such as Git, the commands get.
SYSTEM = (
    "/System/Library/CoreServices/SystemVersion.plist",
    os.path.join(contain.COMMAND_LINE_TOOLS, "usr/bin/git"),
)
# Apple's mktemp prefers a folder that the sandbox closes over TMPDIR.
MKTEMP = """#!/bin/sh
for last; do :; done
case "$last" in ""|-d|-q|-dq|-qd|-u) exec /usr/bin/mktemp "$@" "$TMPDIR/tmp.XXXXXXXXXX";; esac
exec /usr/bin/mktemp "$@"
"""


def tools():
    return contain.folder("tools")


def program(mode):
    return os.path.join(tools(), PROGRAMS[mode])


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for part in iter(lambda: fh.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def program_sha(mode):
    """One hash for the program with its helpers."""
    found = [sha(program(mode))]
    found += [sha(os.path.join(tools(), name)) for name in HELPERS.get(mode, ())]
    return hashlib.sha256(" ".join(found).encode()).hexdigest() if found[1:] else found[0]


@functools.cache
def _tree_sha(place):
    found = {}
    for top in SHARED:
        for here, below, files in os.walk(os.path.join(place, top)):
            below[:] = [d for d in below if d != "__pycache__"]
            for name in files + [d for d in below if os.path.islink(os.path.join(here, d))]:
                path = os.path.join(here, name)
                link = os.path.islink(path)
                found[os.path.relpath(path, place)] = (
                    os.readlink(path) if link else [sha(path), os.access(path, os.X_OK)]
                )
    for path in (*SYSTEM, os.path.realpath(shutil.which("git") or "git")):  # the last makes clones
        found[path] = sha(path) if os.path.exists(path) else None
    return hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()


def shared_sha():
    """One hash for the tools that every reviewer uses, read once per command."""
    return _tree_sha(tools())


def record_path():
    return os.path.join(tools(), "tools.json")


def recorded():
    """``{mode: {"version", "sha256"}}`` as written by ``setup``."""
    try:
        with open(record_path(), encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}


def checked(mode):
    """The recorded facts of a program, after a look that it is still that file."""
    facts = recorded().get(mode)
    if not facts:
        raise contain.Refused(f"{mode} is not set up; run `setup` first")
    if program_sha(mode) != facts["sha256"]:
        raise contain.Refused(f"the copy of {mode} changed; run `setup` again")
    return facts


def _codex_source():
    script = shutil.which("codex")
    if not script:
        return None
    package = os.path.dirname(os.path.dirname(os.path.realpath(script)))
    found = glob.glob(
        os.path.join(package, "node_modules/@openai/codex-darwin-*/vendor/*/bin/codex")
    )
    return os.path.dirname(os.path.dirname(found[0])) if found else None


def _claude_source():
    link = shutil.which("claude")
    if not link:
        return None
    versions = os.path.dirname(os.path.realpath(link))
    name = os.path.basename(os.path.realpath(link))
    found = glob.glob(os.path.join(versions, "bundles", f"{name}@*", "claude.app"))
    return max(found, key=os.path.getmtime) if found else None


def _copy(source, target):
    if os.path.isdir(target):
        contain.remove(target)
    elif os.path.exists(target):
        os.unlink(target)
    subprocess.run(["cp", "-cR", source, target], check=True)  # shares the disk blocks


def _python(place):
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": os.path.join(place, "python")}
    home = os.path.join(place, "env")
    if os.path.exists(home):
        contain.remove(home)

    def uv(*args):
        subprocess.run(["uv", *args], check=True, env=env)

    uv("python", "install", PYTHON)
    uv("venv", "--quiet", "--managed-python", "--python", PYTHON, home)
    uv("pip", "install", "--quiet", "--link-mode", "copy", "--python", home, "-r", REQUIREMENTS)


def version(mode):
    """What the copied program says inside the sandbox."""
    with contain.review_folder() as base, contain.Proxy(()) as proxy:
        done = subprocess.run(
            contain.contained([program(mode), "--version"], base, tools(), proxy.port),
            env=contain.environment(base, tools(), proxy.port),
            cwd=os.path.join(base, "repo"),
            capture_output=True,
            text=True,
            timeout=60,
        )
    if done.returncode or not done.stdout.strip():
        raise contain.Refused(f"{mode} does not start in the sandbox: {done.stderr.strip()[-300:]}")
    return done.stdout.strip()


def setup(say=print):
    """Copies what is installed. Call it only while holding ``contain.lock``."""
    place = tools()
    os.makedirs(os.path.join(place, "bin"), exist_ok=True)
    with open(os.path.join(place, "bin", "mktemp"), "w", encoding="utf-8") as fh:
        fh.write(MKTEMP)
    os.chmod(os.path.join(place, "bin", "mktemp"), 0o755)
    facts = {}
    source = _codex_source()
    if source:
        os.makedirs(os.path.join(place, "codex", "bin"), exist_ok=True)
        _copy(os.path.join(source, "bin", "codex"), program("codex"))
        for name in HELPERS["codex"]:
            _copy(os.path.join(source, "bin", os.path.basename(name)), os.path.join(place, name))
        # A search tool for every arm, from Codex's package.
        _copy(os.path.join(source, "codex-path", "rg"), os.path.join(place, "bin", "rg"))
    source = _claude_source()
    if source:
        _copy(source, os.path.join(place, "claude.app"))
    if shutil.which("agy"):
        os.makedirs(os.path.join(place, "agy"), exist_ok=True)
        _copy(os.path.realpath(shutil.which("agy")), program("agy"))
    if shutil.which("gh"):  # for the check of the block only, so not in `bin`
        os.makedirs(os.path.join(place, "check"), exist_ok=True)
        _copy(os.path.realpath(shutil.which("gh")), os.path.join(place, "check", "gh"))
    _python(place)
    for mode in PROGRAMS:
        if os.path.exists(program(mode)):
            facts[mode] = {"version": version(mode), "sha256": program_sha(mode)}
            say(f"{mode}: {facts[mode]['version']}")
        else:
            say(f"{mode}: not installed on this computer")
    with open(record_path(), "w", encoding="utf-8") as fh:
        json.dump(facts, fh, indent=1)
    return facts
