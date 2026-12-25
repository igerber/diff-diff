---
description: Release a new version end to end - notes, tests, tag, PyPI, merge back
argument-hint: "<version> (e.g., 2.2.0)"
---

# Release a New Version

Releases version `$ARGUMENTS` from a branch. `main` stays open the whole time: what merges there after
the branch is cut belongs to the next release, so never ask the user to hold other work.

If no version was given, or it is not `X.Y.Z`, ask for it. Below, `VERSION` stands for it; write it out in
the commands, because shell variables do not survive between Bash calls.

**What the user has agreed to.** Running this command covers the branch, the PR, the `ready-for-ci` label
on that PR (step 7) and the test runs. The user's "publish" in step 8 covers the tag, the GitHub
release, the upload to PyPI and the merge of that same PR into `main`. Nothing here applies to another PR.
`release.py` makes the mechanical checks; do not tag, publish or merge in any other way.

**Stop and ask** when a check fails for a reason that needs a code change, when a finding needs the user's
judgement (`/address-ci-review` step 4), when the merge back has a conflict, or when the date has
changed since the notes were compiled and the fix is not only the date.

## Steps

### 1. Choose the commit

The working tree must be clean.

```bash
python3 .claude/scripts/release.py base
```

It reads the test runs of `main`. When it prints `green`, release from the `commit` it printed. Otherwise:

- something is still running: wait for it, or use an older commit with `--commit`;
- something failed: report it and stop. Do not start a release from a red commit.

Say which PRs since the last tag the release contains, and which open PRs with `priority: high` fixes
it leaves out.

### 2. Cut the branch

```bash
git switch -c release-VERSION COMMIT
```

### 3. Compile the notes

```bash
OLD_VERSION="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' diff_diff/__init__.py)"
python3 .claude/scripts/changelog_compile.py compile --version VERSION --date "$(date +%F)" --previous-version "$OLD_VERSION"
```

- **Exit 0**: the section and its comparison link are written, and the fragments deleted.
- **Exit 4**: it was compiled before. The printed date is the release date; check every file of step 4
  one by one.
- **Any other exit**: report the message and stop. When there are no fragments because every merged PR was
  tooling, commit a short `### Internal` fragment that describes the release, and run it again.

### 4. Set the version

| File | Line |
|---|---|
| `diff_diff/__init__.py` | `__version__ = "VERSION"` |
| `pyproject.toml` | `version = "VERSION"` |
| `rust/Cargo.toml` | `version = "VERSION"`, the one under `[package]` |
| `diff_diff/guides/llms-full.txt` | `- Version: VERSION` |
| `CITATION.cff` | `version: "VERSION"` and `date-released: "YYYY-MM-DD"`, the date in the `CHANGELOG.md` header |
| `tests/test_naming_guard.py` | for a new major or minor version, its entry in `_NEXT_RELEASE` |

### 5. Check the notes and run the documentation tests

Read the whole compiled section. Fragments were written one at a time, so look for:

- "not fixed yet" remarks about something that another fragment fixes
- claims that are wider than the code; run the example when in doubt
- two notes about the same thing

Then run the tests of the documentation job, a few minutes; they catch what a version bump breaks:

```bash
grep -oE 'tests/test_[a-z0-9_]+\.py' .github/workflows/docs-tests.yml | sort -u | DIFF_DIFF_BACKEND=python xargs .venv/bin/python -m pytest -q -n auto
python3 .claude/scripts/changelog_compile.py check
```

### 6. Review and open the PR

Commit. Run `/ai-review-local --timeout 1800` until it is clean, then `/submit-pr "release: VERSION"`. The PR
must target `main`. Then start the full checks at once; they run while CI reviews the notes:

```bash
python3 .claude/scripts/release.py start --version VERSION
```

Start the wait with Bash `run_in_background: true`:

```bash
python3 .claude/scripts/release.py watch --version VERSION
```

**Never rebase this branch or merge `main` into it before the release**, also when `/submit-pr` or
`/address-ci-review` offers it: that would ship work that came after the cut. Being behind `main` is
normal here. If the PR has a conflict, stop and ask.

Handle the AI review with `/address-ci-review`. Every push makes a new commit, so run `start` and `watch`
again after it; `start` cancels the runs of the older commit.

When a check fails:

- **Not our code** (a mirror or runner problem): `gh run rerun RUN --failed`, and watch again.
- **Anything else**: find the cause, then report it with a proposed fix and stop. The fix goes on this
  branch and reaches `main` with it; its note goes straight into the `[VERSION]` section.

### 7. Ready

When `watch` prints `passed` and the review of that commit is handled:

```bash
python3 .claude/scripts/release.py publish --version VERSION --commit COMMIT --dry-run
```

`COMMIT` is the release commit in full. Only when it prints `ready`, label the PR it names, with the
full address from its `pr:` line:

```bash
gh pr edit PR_URL --add-label ready-for-ci
```

The label starts the PR's own tests, which the merge in step 10
waits for; they come this late so that they do not take runners from the release checks. If the dry run
reports only the date, correct it in `CHANGELOG.md` and `CITATION.cff` before labeling, and repeat
step 6 for the new commit.

### 8. Ask

Show the commit, the result of each check, the headline notes, and every P0 and P1 finding from all
reviews with its ruling. Ask in its own last paragraph whether to publish, and say that the tag and the
PyPI version cannot be undone. **End the turn.** Only a clear yes to that question counts.

### 9. Publish

```bash
python3 .claude/scripts/release.py publish --version VERSION --commit COMMIT
```

It repeats every check, then creates the tag and the GitHub release together. That starts the upload.

- `refused`: nothing was published. Report why.
- `result unknown`: the tag or the release may exist. Running the same command again is safe: it
  goes on from the tag, and refuses when the release exists.

Then, in the background, wait for PyPI:

```bash
python3 .claude/scripts/release.py verify --version VERSION
```

If the upload failed, report the run and rerun **only its failed jobs** (`gh run rerun RUN --failed`). They
upload the same files, and PyPI accepts an identical file again. Running all jobs would build new files,
which PyPI refuses.

### 10. Merge back

When `verify` prints `complete` and the PR's tests are done:

```bash
python3 .claude/scripts/release.py merge-back --version VERSION --pr PR --commit COMMIT
```

`PR` and `COMMIT` are the ones that the user approved in step 8.

It merges with a merge commit, so that `main` contains the tag. When a check is red, or there is a
conflict, report it: the release itself is out, and `main` can wait. Then:

```bash
git switch main && git pull --ff-only
git branch -d release-VERSION
git push origin --delete release-VERSION
```

GitHub may have deleted the remote branch already.

### 11. Report

The release and PyPI links, the number of files, the merge, and what the next release already has
(fragments in `changelog.d/`).
