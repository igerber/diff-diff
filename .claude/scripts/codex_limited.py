"""The local AI review of a branch with a contributor's code: codex that can read only this worktree.

``--sandbox read-only``, which the normal review uses (``openai_review.call_codex``), stops writes but
lets codex's commands read everything the maintainer can. Here a permission profile leaves them the
worktree, the shared git folder and the tools, without a network. Codex's channels besides commands
(MCP servers, plugins, hooks, connectors, web search) and the maintainer's environment are off.

``review`` tries the limits first, with ``codex sandbox`` and the same profile, and raises when one does
not hold. ``openai_review.main`` decides when it is used. Tried with codex-cli 0.172.0.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import uuid
from typing import Dict, List, Optional, Tuple

PROFILE = "contributor-review"
PROBE_VARIABLE = "DIFF_DIFF_REVIEW_PROBE"
PROBE_S = 60
_OFF = (
    "apps",
    "browser_use",
    "computer_use",
    "goals",
    "hooks",
    "image_generation",
    "in_app_browser",
)
_OFF += ("memories", "multi_agent", "plugins", "remote_plugin")

# Prints one word per thing that worked. $1 login file, $2 home, $3 and $4 files to write.
_PROBE = f"""
ls . >/dev/null 2>&1 && echo worktree
git log -1 --format=tformat:git 2>/dev/null
head -c 1 "$1" >/dev/null 2>&1 && echo LOGIN-FILE
ls "$2" >/dev/null 2>&1 && echo HOME-FOLDER
(: > "$3") 2>/dev/null && echo WRITE-WORKTREE
(: > "$4") 2>/dev/null && echo WRITE-GIT
[ -n "${{{PROBE_VARIABLE}:-}}" ] && echo ENVIRONMENT
echo done
"""


def _line(argv: List[str]) -> str:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=PROBE_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"cannot run {argv[0]}: {exc}") from None
    if done.returncode != 0 or not done.stdout.strip():
        raise RuntimeError(f"{' '.join(argv[:2])} failed: {done.stderr.strip()[-300:]}")
    return done.stdout.strip()


def git_folder(repo_root: str) -> str:
    argv = ["git", "-C", repo_root, "rev-parse", "--path-format=absolute", "--git-common-dir"]
    return os.path.realpath(_line(argv))


def options(repo_root: str) -> List[str]:
    """The limits as ``-c`` options: no file on disk can change them."""
    developer = _line(["xcode-select", "-p"]) if sys.platform == "darwin" else ""
    # `:minimal` lets the temporary folders through, where other sessions keep files.
    files: Dict[str, object] = {":minimal": "read", ":workspace_roots": {".": "read"}}
    for path in (git_folder(repo_root), "/opt/homebrew", developer):
        if path and os.path.isdir(path):
            files[path] = "read"
    for path in ("/private/tmp", "/private/var/folders"):
        files[path] = "deny"
    # Apple's /usr/bin/git writes a cache file on each start; the real one does not.
    places = [f"{developer}/usr/bin"] if developer else []
    path = ":".join([*places, "/opt/homebrew/bin", "/usr/bin", "/bin"])
    settings = {
        "default_permissions": PROFILE,
        f"permissions.{PROFILE}.filesystem": files,
        "approval_policy": "never",
        "web_search": "disabled",
        "shell_environment_policy.inherit": "core",
        "shell_environment_policy.set": {"GIT_CONFIG_GLOBAL": "/dev/null", "PATH": path},
        **{f"features.{name}": False for name in _OFF},
    }
    return [word for key, value in settings.items() for word in ("-c", f"{key}={_toml(value)}")]


def _toml(value: object) -> str:
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(k)}={_toml(v)}" for k, v in value.items()) + "}"
    return json.dumps(value)


def login_file() -> str:
    home = os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex")
    return os.path.join(home, "auth.json")


def probe(repo_root: str) -> None:
    """Raise unless commands under the profile can do what a review needs, and nothing else."""
    login = login_file()
    if not os.access(login, os.R_OK):
        raise RuntimeError(f"{login} is not there, so the limits cannot be tried")
    mark = f"codex-probe-{uuid.uuid4().hex[:8]}"
    written = [os.path.join(repo_root, mark), os.path.join(git_folder(repo_root), mark)]
    argv = ["codex", "sandbox", *options(repo_root), "--", "/bin/sh", "-c", _PROBE, "sh", login]
    argv += [os.path.expanduser("~"), *written]
    try:
        done = subprocess.run(
            argv,
            cwd=repo_root,
            env={**os.environ, PROBE_VARIABLE: "1"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=PROBE_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"codex's limits could not be tried: {exc}") from None
    finally:
        for path in written:
            if os.path.exists(path):
                os.unlink(path)
    found = done.stdout.split()
    if done.returncode != 0 or found != ["worktree", "git", "done"]:
        what = " ".join(found) or done.stderr.strip()[-300:]
        raise RuntimeError(
            f"codex's limits do not hold (expected: worktree git done; found: {what}). "
            "The review of a contributor's code was not started."
        )


def command(model: str, repo_root: str, output_path: str, effort: str) -> List[str]:
    """No ``--sandbox``: it would replace the profile."""
    argv = ["codex", "exec", "--model", model, "--ephemeral", "--ignore-user-config"]
    argv += ["--ignore-rules", "--strict-config", "-c", f"model_reasoning_effort={effort}"]
    return [*argv, *options(repo_root), "--cd", repo_root, "-o", output_path]


def review(
    prompt: str,
    model: str,
    repo_root: str,
    effort: str = "xhigh",
    timeout_s: Optional[float] = None,
) -> Tuple[str, dict]:
    """Like ``openai_review.call_codex``: ``(review, usage)``, or a RuntimeError."""
    repo_root = os.path.realpath(repo_root)
    probe(repo_root)
    with tempfile.TemporaryDirectory(prefix="codex-review-") as folder:
        question, answer = os.path.join(folder, "prompt.txt"), os.path.join(folder, "review.md")
        with open(question, "w", encoding="utf-8") as handle:
            handle.write(prompt)
        # stdin from a file and output straight to the terminal: no pipe that could fill up.
        with open(question, encoding="utf-8") as stdin:
            try:
                code = subprocess.run(
                    command(model, repo_root, answer, effort),
                    stdin=stdin,
                    stdout=sys.stderr.fileno(),
                    timeout=timeout_s,
                ).returncode
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"codex exec timed out after {timeout_s}s") from None
            except OSError as exc:
                raise RuntimeError(f"codex exec did not start: {exc}") from None
        if code != 0:
            raise RuntimeError(f"codex exec failed (exit {code}), see above")
        try:
            with open(answer, encoding="utf-8") as handle:
                text = handle.read()
        except FileNotFoundError:
            text = ""
    if not text.strip():
        raise RuntimeError("codex produced no output, see above")
    return text, {"backend": "codex", "input_tokens": None, "output_tokens": None}
