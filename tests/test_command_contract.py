"""Contract tests over the /submit-pr and /push-pr-update command markdown.

The safety of these commands lives partly in prose (the model follows the steps), so
`pr_prepare.py` and `git commit --file` being safe in isolation is not enough — the
commands must actually use them. These lightweight checks read the command files and
fail if a heredoc-based `git commit` is reintroduced, raw values are interpolated, or a
base-referencing git command runs before the base is validated. They scan **fenced
`bash` blocks only**, so prose references to an anti-pattern (in backticks, mid-
sentence) are never mistaken for executable lines.
"""

import os
import pathlib
import re
import subprocess
import sys

import pytest

_COMMANDS = pathlib.Path(__file__).resolve().parent.parent / ".claude" / "commands"
_FILES = ["submit-pr.md", "push-pr-update.md", "address-ci-review.md"]


def _bash_block_lines(text):
    """Yield (line_number, line) for every line inside a ```bash fenced block.

    Line numbers are 1-indexed, matching editor display and the other checks here.
    """
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if re.match(r"^\s*```bash\b", lines[i]):
            j = i + 1
            while j < len(lines) and not re.match(r"^\s*```\s*$", lines[j]):
                yield j + 1, lines[j]
                j += 1
            i = j + 1
        else:
            i += 1


# A real heredoc commit is a *command line* beginning with `git commit -m "$(cat`.
_HEREDOC_COMMIT = re.compile(r"^\s*git commit -m \"\$\(cat")
# A git command performing a `..` range (needs a base ref) — matched anywhere on the
# line, so it also catches `TITLE="$(git log "$BASE"..HEAD)"`.
_BASE_RANGE_CMD = re.compile(r"git (?:log|diff|rev-list)\b[^\n]*\.\.")
# The actual helper invocation (not a prose mention).
_PREPARE_INVOKE = re.compile(r"^\s*python3 \.claude/scripts/pr_prepare\.py\b")


def _read(name):
    if not _COMMANDS.is_dir():
        # No command dir at all → installed distribution without repo tooling.
        pytest.skip("command dir not present (installed distribution)")
    path = _COMMANDS / name
    # In a real checkout a missing hardened command is a lost safety boundary, not a
    # reason to skip — fail loudly so deleting the file cannot leave the suite green.
    assert path.exists(), f"{name} is missing from a repo checkout — safety contract lost"
    return path.read_text()


_REQUIRED_COMMANDS = [
    "submit-pr.md",
    "push-pr-update.md",
    "address-ci-review.md",
    "contrib-pr.md",
    "worktree-new.md",
    "worktree-rm.md",
]


@pytest.mark.parametrize("name", _REQUIRED_COMMANDS)
def test_required_command_present_in_checkout(name):
    if not _COMMANDS.is_dir():
        pytest.skip("not a repo checkout")
    assert (_COMMANDS / name).exists(), f"{name} deleted from a checkout — contract lost"


@pytest.mark.parametrize("name", _FILES)
def test_no_active_heredoc_commit(name):
    offenders = [(n, ln) for n, ln in _bash_block_lines(_read(name)) if _HEREDOC_COMMIT.match(ln)]
    assert not offenders, f"{name} has heredoc `git commit -m` line(s): {offenders}"


@pytest.mark.parametrize("name", _FILES)
def test_uses_git_commit_file(name):
    assert "git commit --file" in _read(
        name
    ), f"{name} must commit via `git commit --file`, not a heredoc"


def test_submit_pr_has_no_raw_value_interpolation():
    """No raw title/branch/base pasted into a shell command; all flow through files."""
    text = _read("submit-pr.md")
    assert '--title "$RAW' not in text
    assert not re.search(r'--(branch|base) "\$RAW', text)


def test_submit_pr_has_zero_diff_guard():
    """submit-pr must guard against a clean zero-commits-ahead branch (else it creates
    and pushes a useless branch, then gh pr create fails on an empty diff). The idempotent
    reframe removed the blanket 'nothing to submit' exit; the guard must be scoped to
    'zero commits ahead of base'."""
    text = _read("submit-pr.md")
    assert re.search(
        r'rev-list --count "\$BASE_REMOTE/\$BASE_BRANCH\.\.HEAD"', text
    ), "submit-pr must compare HEAD to the base to detect a zero-diff branch"
    assert "Nothing to submit" in text, "submit-pr must still exit on a genuine zero-diff"


def test_submit_pr_idempotency_check_compares_base_and_draft():
    """The existing-PR idempotency check must not treat ANY open PR as success — it must
    compare baseRefName/isDraft. Assert the fields are on the *executable* `gh pr view`
    command line (its --json argument), not merely somewhere in the prose."""
    view_lines = [
        ln
        for _, ln in _bash_block_lines(_read("submit-pr.md"))
        if "gh pr view" in ln and "--json" in ln
    ]
    assert view_lines, "no executable `gh pr view --json` idempotency query found"
    assert any(
        "baseRefName" in ln and "isDraft" in ln for ln in view_lines
    ), "the gh pr view idempotency query must fetch baseRefName AND isDraft to compare them"


def test_submit_pr_no_base_range_command_before_validation():
    """The raw --base must not reach a shell before pr_prepare.py validates it. No git
    command performing a base `..` range may appear, in any bash block, before the
    actual helper invocation — this is the exact P0 class where title generation ran
    `git log <base>..HEAD` on the raw base. Scans fenced bash only (prose references are
    not matched) and locates the real `python3 …pr_prepare.py` line, not a prose
    mention of it."""
    text = _read("submit-pr.md")
    lines = text.splitlines()
    inv_line = next((n for n, ln in enumerate(lines, 1) if _PREPARE_INVOKE.match(ln)), None)
    assert inv_line is not None, "no actual `python3 …/pr_prepare.py` invocation found"
    offenders = [
        (n, ln) for n, ln in _bash_block_lines(text) if n < inv_line and _BASE_RANGE_CMD.search(ln)
    ]
    assert not offenders, f"base-range git command before validation: {offenders}"


# ---------------------------------------------------------------------------
# worktree-new safety guards. (worktree-rm's destructive-logic rewrite was reverted
# to its main version in this PR — see PR notes — so it has no guards to assert here.)
# ---------------------------------------------------------------------------

_WORKTREE_NEW_REQUIRED = [
    "ls-remote --symref",  # default branch from the remote, not `gh repo view <alias>`
    "FRESH_OK",  # unverified freshness is surfaced, not treated as in-sync
]


@pytest.mark.parametrize("pattern", _WORKTREE_NEW_REQUIRED)
def test_worktree_new_keeps_guard(pattern):
    assert pattern in _read("worktree-new.md"), f"worktree-new.md lost guard: {pattern!r}"


def test_worktree_new_no_gh_repo_view_alias():
    # `gh repo view "$BASE_REMOTE"` treats a remote alias as owner/repo; must not recur.
    # Skip `#` comment lines — the fix documents the anti-pattern in a bash comment.
    offenders = [
        (n, ln)
        for n, ln in _bash_block_lines(_read("worktree-new.md"))
        if not ln.lstrip().startswith("#") and re.search(r'gh repo view "\$BASE_REMOTE"', ln)
    ]
    assert not offenders, f"worktree-new uses gh repo view with a remote alias: {offenders}"


def _venv_block():
    """The ```bash block of worktree-new step 5 that selects VENV_PY and builds the venv."""
    blocks = re.findall(r"^```bash\n(.*?)^```", _read("worktree-new.md"), flags=re.S | re.M)
    matches = [b for b in blocks if 'VENV_PY=""' in b]
    assert len(matches) == 1, "expected exactly one VENV_PY selection block"
    return matches[0]


def _venv_check_code():
    m = re.search(r'"\$CAND_PATH" -c \'([^\']+)\'', _venv_block())
    assert m, "interpreter range check not found"
    return m.group(1)


def test_worktree_new_venv_block_shape():
    # A bare `python3 -m venv` picked up an activated older venv, and `"$WORKTREE_PATH[dev]"`
    # is an array subscript in zsh (expands to ""). Selection and install share one block
    # because VENV_PY does not survive between Bash calls.
    block = _venv_block()
    assert not re.search(r"^\s*python3 -m venv\b", block, flags=re.M)
    assert '[dev]"' not in block
    assert '"$VENV_PY" -m venv' in block
    assert "pip install -e '.[dev]'" in block


_REPO = _COMMANDS.parent.parent


def _python_support():
    """(floor, sorted classifier minor versions) from pyproject.toml's [project] table.
    requires-python must be exactly `>=3.N`: any upper bound makes pip on a newer Python
    fall back to the last release without one (#1019). Every version classifier must be
    a Python 3 minor version."""
    import tomllib

    project = tomllib.loads((_REPO / "pyproject.toml").read_text())["project"]
    spec = re.fullmatch(r">=\s*3\.(\d+)", project["requires-python"].strip())
    assert spec, f"requires-python must be exactly '>=3.N', found {project['requires-python']!r}"
    prefix = "Programming Language :: Python :: "
    versions = [
        c[len(prefix) :] for c in project["classifiers"] if c.startswith(prefix) and "." in c
    ]
    assert versions, "no Python version classifiers"
    assert all(re.fullmatch(r"3\.\d+", v) for v in versions), versions
    return int(spec.group(1)), sorted(int(v.split(".")[1]) for v in versions)


def test_worktree_new_venv_range_matches_pyproject():
    # The selector's range and candidate list run from requires-python's floor to the
    # newest version classifier (requires-python has no upper bound).
    # Read the skill first: _read() skips outside a repo checkout (CI runs a copy of
    # tests/ from /tmp, where pyproject.toml is absent too).
    block = _venv_block()
    check = _venv_check_code()
    floor, minors = _python_support()
    newest = minors[-1]
    assert f"(3, {floor}) <=" in check
    assert f"< (3, {newest + 1})" in check
    loop = re.search(r"for CAND in ([^;]+);", block)
    assert loop, "candidate loop not found"
    cands = loop.group(1).split()
    assert cands == ["python3"] + [f"python3.{v}" for v in range(newest, floor - 1, -1)]


def test_python_support_metadata():
    """requires-python is `>=3.N` with no upper bound, its floor is the oldest version
    classifier, and every wheel list in build-wheels.yml builds exactly the classifier
    versions."""
    if not (_REPO / "pyproject.toml").exists() or not (_REPO / ".github").is_dir():
        pytest.skip("not a repo checkout")
    wheels = _REPO / ".github" / "workflows" / "build-wheels.yml"
    # In a checkout a missing wheel workflow is lost release machinery, not a skip.
    assert wheels.exists(), "build-wheels.yml is missing from a repo checkout"
    floor, minors = _python_support()
    assert floor == minors[0], (floor, minors)
    assert minors == list(range(floor, minors[-1] + 1)), f"gap in classifiers: {minors}"
    text = wheels.read_text()
    loop = re.search(r"for pyver in ([\d ]+); do", text)
    assert loop, "Linux wheel loop not found"
    # Compare whole targets, so a wrong major version (411, '4.11') fails too.
    assert sorted(loop.group(1).split()) == sorted(f"3{v}" for v in minors), loop.group(1)
    matrices = re.findall(r"python-version: \[([^\]]+)\]", text)
    assert len(matrices) == 2, f"expected the macOS and Windows matrices, found {matrices}"
    for listed in matrices:
        got = sorted(v.strip(" '\"") for v in listed.split(","))
        assert got == sorted(f"3.{v}" for v in minors), (listed, minors)


def test_worktree_new_venv_range_check(monkeypatch):
    # Accepts the floor and the newest classifier, rejects one minor version outside each.
    import sys

    code = _venv_check_code()  # skips outside a repo checkout
    floor, minors = _python_support()
    newest = minors[-1]
    cases = [
        ((3, floor - 1, 12), False),
        ((3, floor, 0), True),
        ((3, newest, 0), True),
        ((3, newest + 1, 0), False),
    ]
    for version, ok in cases:
        monkeypatch.setattr(sys, "version_info", version)
        with pytest.raises(SystemExit) as exc:
            exec(code, {})
        assert (exc.value.code == 0) is ok, version


# A shell assignment that pastes a raw <placeholder> value into shell source — the
# class behind every injection finding this PR closed (title, base, filename stem).
# A git filename/title with `$()` or backticks executes at such an assignment.
_PLACEHOLDER_ASSIGN = re.compile(r'^\s*[A-Za-z_][A-Za-z0-9_]*="<[^>]+>"')

# The hardened workflow commands. (review-plan.md / revise-plan.md retired in the
# Step-3 skill migration — their plan-review contracts moved to
# tests/test_plan_review_skill.py, targeting .claude/skills/plan-review/SKILL.md.)
_HARDENED = [
    "submit-pr.md",
    "push-pr-update.md",
    "address-ci-review.md",
    "pre-merge-check.md",
    "worktree-new.md",
    "worktree-rm.md",
]


@pytest.mark.parametrize("name", _HARDENED)
def test_no_raw_placeholder_assignment(name):
    """Invariant: no command pastes a raw value into a shell assignment. Discovered
    filenames, titles, and bases must be consumed as data (files, NUL streams, or the
    model's reasoning), never `VAR="<placeholder>"` — a `$(...)`/backtick payload would
    execute at the assignment. (This catches the ASSIGNMENT form; pre-merge-check, which
    must pass filenames as command ARGUMENTS, is additionally guarded below.)"""
    offenders = [
        (n, ln) for n, ln in _bash_block_lines(_read(name)) if _PLACEHOLDER_ASSIGN.match(ln)
    ]
    assert not offenders, f"{name} pastes a raw value into a shell assignment: {offenders}"


_SCAN_COMMANDS = ["pre-merge-check.md", "submit-pr.md", "push-pr-update.md"]


@pytest.mark.parametrize("name", _SCAN_COMMANDS)
def test_commands_invoke_premerge_scan(name):
    """The methodology pattern checks over changed filenames must go through the
    argv-safe helper (premerge_scan.py), never a shell grep over paths. All three
    commands that run those checks must invoke it."""
    assert "premerge_scan.py" in _read(
        name
    ), f"{name} must run pattern checks via premerge_scan.py, not a shell grep"


def test_push_pr_update_no_raw_ref_interpolation():
    """push-pr-update must not paste a git-controlled ref (`<comparison-ref>` /
    `<default-branch>`) into an executable command — git accepts `$()`/backticks in ref
    names. Refs are resolved into shell variables and used quoted. Scans bash blocks
    only, so the prose guard mentioning the placeholder is not matched."""
    offenders = [
        (n, ln)
        for n, ln in _bash_block_lines(_read("push-pr-update.md"))
        if re.search(r"<(comparison-ref|default-branch)>", ln)
    ]
    assert not offenders, f"push-pr-update interpolates a raw ref placeholder: {offenders}"


def test_push_pr_update_ref_vars_are_quoted():
    """It is not enough to reject the raw placeholder — a *bare* `$COMPARISON_REF..HEAD`
    (unquoted) would still let a `$()`/backtick in the ref's value execute. Assert every
    `$COMPARISON_REF`/`$DEFAULT_BRANCH` use in a bash block is quoted (preceded by `"` or
    inside a double-quoted span)."""
    bare = []
    for n, ln in _bash_block_lines(_read("push-pr-update.md")):
        for m in re.finditer(r"\$(?:COMPARISON_REF|DEFAULT_BRANCH)\b", ln):
            before = ln[: m.start()]
            quoted = before.rstrip().endswith('"') or (before.count('"') % 2 == 1)
            if not quoted:
                bare.append((n, ln.strip()))
    assert not bare, f"push-pr-update has BARE (unquoted) ref variable use: {bare}"


def test_quoted_ref_variable_does_not_execute(tmp_path):
    """The safety property behind the quoting: a ref *value* holding `$(...)` as data
    (as it would if git ever returned such a ref name) is inert when used through a
    quoted expansion — the exact shape the command uses, `git rev-list "$REF..HEAD"`.
    Single-quote assignment holds the payload as literal data; the quoted use must not
    re-execute it."""
    import subprocess

    script = "REF='x$(touch SHOULD_NOT)'; git rev-list --count \"$REF..HEAD\" 2>/dev/null; true"
    subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True)
    assert not (tmp_path / "SHOULD_NOT").exists(), "quoted ref-var use executed its payload"


# No prose may interpolate a plan path into a shell command at all any more —
# every plan-path operation (snapshot/persist/staleness check) flows through
# plan_snapshot.py via file ingress. The staleness probe included.
def test_pre_merge_check_has_no_filename_grep():
    """No `grep/pytest/git diff` over a `<changed-…files>` placeholder may remain in
    pre-merge-check — that was the filename-as-argument injection surface. Filenames now
    flow only through the helper and `xargs -0` over its NUL-delimited safe lists."""
    offenders = [
        (n, ln)
        for n, ln in _bash_block_lines(_read("pre-merge-check.md"))
        if re.search(r"(grep|pytest|git diff|ls)\b[^\n]*<changed", ln)
    ]
    assert not offenders, f"pre-merge-check still greps changed filenames: {offenders}"


def test_no_gnu_only_xargs_a():
    """`xargs -a` is a GNU extension that BSD/macOS xargs rejects. The run-lists must be
    fed over stdin (`xargs -0 pytest < file`) so pre-merge-check works on macOS."""
    offenders = [
        (n, ln)
        for n, ln in _bash_block_lines(_read("pre-merge-check.md"))
        if re.search(r"xargs\b[^\n]*\s-a\b", ln)
    ]
    assert not offenders, f"GNU-only `xargs -a` (breaks on macOS): {offenders}"


# NOTE: the plan-review command contracts (no-prose-shasum, check-subcommand
# staleness, helper-review-path lookups, scratch-init, per-ingress plan_path
# confirmation) moved to tests/test_plan_review_skill.py when /review-plan +
# /revise-plan were retired for the .claude/skills/plan-review/ skill.


# ---------------------------------------------------------------------------
# The CI review loop: pushes start the watcher, and /address-ci-review pushes only
# through pr_review_watch.py, where the cap and the other checks are.
# ---------------------------------------------------------------------------


def _bash_text(name):
    return "\n".join(ln for _, ln in _bash_block_lines(_read(name)))


def test_review_watch_script_present_in_checkout():
    # test_pr_review_watch.py skips when the script is absent, so its absence from a
    # checkout has to fail here.
    if not _COMMANDS.is_dir():
        pytest.skip("not a repo checkout")
    assert (_COMMANDS.parent / "scripts" / "pr_review_watch.py").exists()


@pytest.mark.parametrize("name", ["submit-pr.md", "push-pr-update.md", "address-ci-review.md"])
def test_pushing_commands_start_the_watcher(name):
    assert re.search(
        r'^\s*python3 (?:-I )?\.claude/scripts/pr_review_watch\.py watch --pr "\$PR" --sha "\$SHA"$',
        _bash_text(name),
        re.MULTILINE,
    ), f"{name} does not start the review watcher for the pushed commit"
    text = _read(name)
    assert "run_in_background: true" in text
    assert "/address-ci-review" in text or name == "address-ci-review.md"


def test_address_ci_review_pushes_only_through_the_script():
    bash = _bash_text("address-ci-review.md")
    assert 'pr_review_watch.py push --pr "$PR" --expect-remote "$SHA"' in bash
    assert not re.search(r"\bgit push\b", bash)


def test_address_ci_review_records_readiness_through_the_script():
    bash = _bash_text("address-ci-review.md")
    assert 'pr_review_watch.py ready --pr "$PR" --sha "$SHA" --review "$REVIEW"' in bash


def test_address_ci_review_sends_forks_away_before_it_runs_a_script():
    text = _read("address-ci-review.md")
    assert text.index(
        "it could be the contributor's copy. Go to `/contrib-pr` step 6"
    ) < text.index("```bash")


def test_address_ci_review_never_labels_or_merges():
    text = _read("address-ci-review.md")
    assert not re.search(r"gh pr (merge|edit)|--add-label|--remove-label", text)


def test_contrib_pr_leaves_the_maintainers_actions_alone():
    """No GitHub merge, edit, review or label, no run approval, no comment but the one that starts
    CI's AI review, and no push of its own: the push command comes from `contrib_pr.py outgoing`,
    which leases the commit that was read."""
    text = _read("contrib-pr.md")
    comment = 'gh pr comment "$PR" --repo igerber/diff-diff --body "/ai-review $SHA"'
    assert text.count("gh pr comment") == text.count(comment) == 1
    assert (
        text.index("When the maintainer's yes named the comment")
        < text.index("only when the opener or another comment of theirs is on the PR")
        < text.index(comment)
        < text.index("show the\n      opener with it, to be posted first")
    )
    text = text.replace(comment, "")
    assert not re.search(r"gh (pr|issue) (merge|edit|comment|review|close)|-label\b", text)
    assert not re.search(r"--force|--amend|/approve|gh api -X|gh run", text)
    assert "git push" not in text
    assert "outgoing --pr" in _bash_text("contrib-pr.md")


def test_contrib_pr_reads_before_it_checks_out():
    text = _read("contrib-pr.md")
    order = ["triage --pr", "mark-read --pr", "git worktree add", "merge --no-edit origin/main"]
    places = [text.index(step) for step in order]
    assert places == sorted(places)


def test_contrib_pr_setup_stops_at_the_first_failure():
    """Otherwise a merge conflict is hidden by the exit code of the command after it."""
    text = _read("contrib-pr.md")
    block = text[text.index("git worktree add") :].split("```")[0].strip()
    lines = block.splitlines()
    assert all(line.endswith("&&") for line in lines[:-1])
    settings = "\n".join(lines)
    for name in ("core.hooksPath", "core.attributesFile"):
        assert f'git -C "$WT" config --worktree {name} /dev/null &&' in settings
    assert lines[-1].strip() == 'python3 -I <script> git -C "$WT" merge --no-edit origin/main'


def test_address_ci_review_states_the_scripts_cap():
    script = (_COMMANDS.parent / "scripts" / "pr_review_watch.py") if _COMMANDS.is_dir() else None
    text = _read("address-ci-review.md")
    cap = re.search(r"^MAX_AUTONOMOUS_PUSHES = (\d+)$", script.read_text(), re.MULTILINE).group(1)
    assert f"autonomous pushes used: 1 of {cap}" in text


def test_local_review_uses_no_shared_temp_files():
    """Fixed /tmp names let two worktrees overwrite each other's diff mid-review."""
    text = _read("ai-review-local.md")
    assert "/tmp/" not in text
    for block in re.findall(r"^```bash\n(.*?)^```", text, re.MULTILINE | re.DOTALL):
        # Variables do not persist between Bash calls, so each block derives its own.
        for use, derivation in (("$review_dir/", "review_dir="), ("${head_sha}", "head_sha=")):
            assert use not in block or derivation in block, block
        assert "${comparison_ref}...HEAD" not in block
    # A removal whose target is a shell variable needs approval, which stalls the loop.
    assert not re.search(r'rm -rf? "?\$', _bash_text("ai-review-local.md"))


def test_local_review_passes_refs_as_data():
    """A branch name inside the source of a `python3 -c` program could be executed."""
    bash = _bash_text("ai-review-local.md")
    program = re.search(r'python3 -I -c "(.*?)\n" (.*)', bash, re.DOTALL)
    assert program and "$" not in program.group(1)
    assert program.group(2).startswith('"$branch_name" "$comparison_ref"')


def test_local_review_loads_no_module_from_the_checkout():
    """`python3 -c` puts the current folder first, where a contributor's `json.py` could lie."""
    for name in ("contrib-pr.md", "ai-review-local.md", "address-ci-review.md"):
        # Everything that runs in a contributor's worktree. `python -m pytest` runs in the sandbox.
        assert not re.search(r"python3 (?!-I )", _read(name)), name


@pytest.mark.parametrize(
    "script",
    ["backlog", "changelog_compile", "contrib_pr", "fork_sandbox", "openai_review"]
    + ["pr_review_watch", "premerge_scan"],
)
def test_the_scripts_start_without_the_callers_module_path(script, tmp_path):
    _read("contrib-pr.md")  # skips where only tests/ was copied
    if script == "fork_sandbox" and sys.platform == "win32":
        pytest.skip("for macOS only")
    (tmp_path / "json.py").write_text("raise SystemExit('loaded from the wrong place')")
    argv = [sys.executable, "-I", str(_COMMANDS.parent / "scripts" / f"{script}.py"), "--help"]
    env = {**os.environ, "PYTHONPATH": "."}
    done = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_contributor_code_runs_only_in_the_sandbox():
    text = _read("contrib-pr.md")
    commands = re.sub(r"\\\n", " ", _bash_text("contrib-pr.md")).splitlines()
    runs = re.compile(r"\b(pip|uv|maturin|cargo|pytest|ruff|black|mypy|Rscript)\b|\.venv")
    for line in commands:
        assert not runs.search(line) or re.match(r"\s*python3 -I <sandbox> run ", line), line
    assert text.index("<sandbox> check`") < text.index("git worktree add")
    assert "steps 5 and 6, with" not in text  # the environment of /worktree-new
    # Git that writes files or commits there: without this machine's hooks and filters.
    writes = re.compile(
        r"\bgit (-C \S+ )?(worktree add|merge|cherry-pick|commit|checkout|reset|add) "
    )
    for found in writes.finditer(text):
        assert text[: found.start()].endswith("<script> "), found.group()
    review = _read("address-ci-review.md")
    assert "<script> git" in review
    assert "fork_sandbox.py run" in review


def test_ci_review_of_a_fork_is_the_maintainers_to_start():
    text = _read("contrib-pr.md")
    step = text[text.index("### 6.") : text.index("### 7.")]
    assert (
        step.index("`CI REVIEW:`")
        < step.index("gh pr comment")
        < step.index("say that it is posted")
        < step.index("<watch> watch")
    )
    assert 'python3 -I <watch> watch --pr "$PR" --sha "$SHA"' in step
    assert "Without an overall assessment it is" in step
    # Our own push is marked as read, but not a newer one of the contributor.
    assert "exactly the commit that the push command named" in step
    assert "comment that starts CI's AI review" in text[: text.index("## The scripts")]
    # Steps 1 and 2 there would stop a fork PR: the redirect comes first.
    review = _read("address-ci-review.md")
    assert review.index("**A PR from a fork**") < review.index("### 1. ")


def test_local_review_compares_with_the_remote_the_pr_goes_to():
    bash = _bash_text("ai-review-local.md")
    assert "git remote get-url upstream" in bash
    assert 'gh repo view "$(git remote get-url "$base_remote")"' in bash
    assert "gh pr view --json state,baseRefName" in bash
    assert 'comparison_ref="$base_remote/$base_branch"' in bash
    # In a fork checkout, a bare `gh pr view` can return a PR of the fork itself.
    lookups = [line for line in bash.splitlines() if "gh pr view" in line]
    assert len(lookups) == 2
    assert all('GH_REPO="$base_repo" gh pr view' in line for line in lookups)
