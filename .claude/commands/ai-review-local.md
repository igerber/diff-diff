---
description: Run AI code review locally using Codex CLI or OpenAI API before opening a PR
argument-hint: "[--backend auto|codex|api] [--context minimal|standard|deep] [--include-files <files>] [--token-budget <n>] [--force-fresh] [--full-registry] [--model <model>] [--timeout <seconds>] [--dry-run]"
---

# Local AI Code Review

Run a structured code review using either the **Codex CLI** (agentic, matches CI
quality) or the **OpenAI Responses API** (single-shot, faster). Reviews changes
against the same methodology criteria used by the CI reviewer, but adapted for local
pre-PR use. Designed for iterative review/revision cycles before submitting a PR.

## Backend selection

Two backends are supported:

| Backend | Latency | Cost | Quality |
|---|---|---|---|
| `api` (`gpt-6.2-sol`) | 30-60s (measured on gpt-5.6-sol; untested on gpt-6.2-sol, the codex backend is the validated path) | metered at the `PRICING` rates in `openai_review.py` via `OPENAI_API_KEY`; `--backend api --dry-run` prints the estimate for your diff | Single-shot — won't grep, can't load files on its own initiative |
| `codex` (any auth) | 3-15 min | depends on your `codex login` mode (subscription vs API key) — see codex docs | Agentic — matches CI Codex reviewer, can grep / load files / multi-turn |

Choose with `--backend {auto,codex,api}` (default `auto`):

- **`auto`**: pick `codex` if the `codex` CLI is installed AND `~/.codex/auth.json`
  exists (i.e. `codex login` has been completed); otherwise fall back to `api`.
- **`codex`**: requires `codex` CLI installed (`brew install --cask codex` or
  `npm install -g @openai/codex`) and `codex login` completed. The default model
  (`gpt-6.2-sol`) is **verified on codex-cli 0.172.0** (`codex --version`). 0.162.1
  rejects it, and the run then fails with codex's own `model_not_found` / "model is
  not supported" error; versions in between were not tested. If your CLI rejects
  the model, upgrade it (0.172.0 is known to work), or pass `--model` with a model
  your CLI serves.
- **`api`**: requires `OPENAI_API_KEY` env var. Fast iteration mode.

Notes:
- `codex` uses `--sandbox read-only`, which permits shell command execution
  (`rg`, `grep`, `git diff`) inside Codex's agentic loop — the "read-only" name
  refers to filesystem writes and network access, not shell exec. This is what
  enables the agentic audits.
- **A contributor's code**: when the checked-out commit holds commits of a PR from a fork (`contrib_pr.py triage`
  records them), or commits outside `main` that were not made with your `user.email`, codex runs with a narrower profile instead (`.claude/scripts/codex_limited.py`): it can read
  only the worktree, the shared git folder and the system's tools, and has no web search, MCP servers, plugins
  or connectors. Before each such review, reading the login file and the home folder, writing, and the environment are tried
  with the same limits. If one does not hold, or if the script cannot
  tell whose code it is, the review does not start. Report that; do not work around it.
- Long Codex runs (3-15 min) can be cancelled with CTRL-C; the partial output is
  cleaned up automatically.
- `--context` and `--token-budget` are ignored under the codex backend (Codex
  chooses what to load on its own); the script warns if you pass them.
- **Surface area (informational, non-blocking)**: under the codex backend,
  Codex reads any file under the repo root via `--cd`, and its commands can read other files too
  (except on a contributor's code, see above). This is intrinsic to
  using `codex` as an agentic reviewer — the same surface anyone running
  `codex` directly already accepts via `codex login`. Before invoking codex
  the script does a quick recursive filename scan for obvious secret-bearing
  patterns (`.env`, `.env.local`, `id_rsa`, `*.pem`, `*.key`,
  `secrets.{yml,yaml,json}`, `.netrc`, `.npmrc`, `.pypirc`, etc.; safe
  template variants like `.env.example` excluded; case-insensitive). If any
  matches exist, a stderr notice lists them and codex still runs. CTRL-C and
  switch to `--backend api` (or sanitize the worktree) if you don't want
  Codex to see those files. This is a notice, not a gate — real secret
  prevention belongs at gitignore + code review, not at codex invocation.

## Arguments

`$ARGUMENTS` may contain optional flags:
- `--backend {auto,codex,api}`: Reviewer backend (default: `auto`). See above.
- `--context {minimal,standard,deep}`: Context depth (default: `standard`).
  *Api backend only.*
  - `minimal`: Diff plus the review context every api run sends (criteria, selected
    REGISTRY sections, input contract); no changed-source or import-context files
  - `standard`: Diff + full contents of changed `diff_diff/` source files
  - `deep`: Standard + import-graph expansion (files imported by changed files)
- `--include-files <file1,file2,...>`: Extra files to include as read-only context
  (filenames resolve under `diff_diff/`, or use paths relative to repo root).
  *Api backend only.*
- `--token-budget <n>`: Max estimated input tokens before dropping import-context
  files (default: 200000). Changed source files are always included regardless of budget.
  *Api backend only.*
- `--force-fresh`: Skip delta-diff mode, run a full fresh review even if previous state exists
- `--full-registry`: Include the entire REGISTRY.md instead of selective sections
- `--model <name>`: Override the model (default: `gpt-6.2-sol`). Applies to both backends.
- `--timeout <seconds>`: applies to both backends: on the api backend an HTTP request timeout (900 s default for reasoning models: gpt-5.4/gpt-5.5/gpt-5.6*/gpt-6*, *-pro, o1/o3/o4; 300 otherwise), on the codex backend a hard wall-clock cap on the codex process (uncapped when omitted). `0` means no timeout on either backend.
- `--dry-run`: Print the compiled prompt without invoking the chosen backend
  (no API call, no codex subprocess)

**Reasoning models** (`gpt-5.4-pro`, `o3`, `o4-mini`, etc.) on the api backend:
Reviews may take 10-15 minutes. For deep reviews with reasoning models, combine
`--token-budget` with `--model` (the cost estimate models the <=272K-input
pricing tier only; a 500K budget can bill at the higher tier):
```
/ai-review-local --backend api --model gpt-5.4-pro --token-budget 500000 --context deep
```

**Codex backend** for CI-quality review:
```
/ai-review-local --backend codex
# or just `/ai-review-local` if codex is installed + logged in (auto-detects)
```

## Constraints

This skill does not modify source code files. It may:
- Create a commit if there are uncommitted changes (Step 3)
- Create/update review artifacts in `.claude/reviews/` (gitignored)
- Write temporary files to this worktree's `git rev-parse --git-path ai-review` directory (each run
  overwrites them)

Step 5 invokes the chosen backend:
- **api backend**: single external HTTP call to OpenAI Responses API. The script
  first scans the exact prompt for secrets (patterns of `/pre-merge-check` Section 2.6).
- **codex backend**: spawns `codex exec` as a subprocess, which talks to
  OpenAI iteratively under a read-only sandbox. The script prints a stderr
  notice if obvious sensitive-filename patterns are present in the repo
  (informational; codex still runs). The api backend's secret scan
  doesn't apply — Codex's read surface is at least the whole repo, intrinsic to using
  it as an agentic reviewer.

## Instructions

### Step 1: Parse Arguments

Parse `$ARGUMENTS` for the optional flags listed above. All flags are optional —
the default behavior (auto-detect backend, standard context for api or
agentic loading for codex, selective registry, gpt-6.2-sol)
requires no arguments.

### Step 2: Validate Prerequisites

Run these checks in parallel:

```bash
# Check api-backend key is set (only required if backend resolves to api)
test -n "$OPENAI_API_KEY" && echo "API key: set" || echo "API key: MISSING"

# Check codex backend availability (auto-detect)
which codex >/dev/null 2>&1 && test -f ~/.codex/auth.json \
  && echo "Codex: installed + logged in" \
  || echo "Codex: not available (install + run 'codex login' to enable)"

# Check script exists
test -f .claude/scripts/openai_review.py && echo "Script: found" || echo "Script: MISSING"
```

The script resolves the backend itself (`auto` picks codex if available, else
api). The OpenAI API key is only required when the resolved backend is `api`.

If the resolved backend will be `api` (no codex available, or `--backend api`)
and the key is missing (and not `--dry-run`):
```
Error: OPENAI_API_KEY is not set (required for api backend).

Options:
1. Install + log in to codex (matches CI quality):
   brew install --cask codex
   codex login
   (then run /ai-review-local — auto-detect picks codex)

2. Set up an API key:
   Get a key from https://platform.openai.com/api-keys
   echo 'export OPENAI_API_KEY=sk-...' >> ~/.zshrc
   source ~/.zshrc
```

If the script is missing:
```
Error: .claude/scripts/openai_review.py not found.
This file should be checked into the repository.
```

Ensure the reviews directory exists:
```bash
mkdir -p .claude/reviews
```

### Step 3: Commit Changes and Generate Diff

Determine and validate the comparison ref. Fetch first and prefer `origin/`: CI reviews against the
remote branch that the PR targets, and a stale local one would put other people's merged commits in the diff.
In a fork, the PR goes to `upstream` (as in `/submit-pr`), so that is the remote to compare with.

```bash
if git remote get-url upstream >/dev/null 2>&1; then base_remote=upstream; else base_remote=origin; fi

# Both PR lookups in this step name the repository: in a fork, a bare `gh` can pick the fork's own PR
base_repo=$(gh repo view "$(git remote get-url "$base_remote")" --json nameWithOwner --jq .nameWithOwner 2>/dev/null || true)

# The branch an open PR targets, otherwise that repository's default branch
base_branch=$(GH_REPO="$base_repo" gh pr view --json state,baseRefName --jq 'select(.state=="OPEN") | .baseRefName' 2>/dev/null || true)
[ -n "$base_branch" ] || base_branch=$(gh repo view "$(git remote get-url "$base_remote")" --json defaultBranchRef --jq '.defaultBranchRef.name' 2>/dev/null || echo "main")

git fetch --quiet "$base_remote" "$base_branch" \
    || echo "Warning: fetch failed; comparing against the last fetched $base_branch"

if git rev-parse --verify "$base_remote/$base_branch" >/dev/null 2>&1; then
    comparison_ref="$base_remote/$base_branch"
else
    comparison_ref="$base_branch"
fi
```

If the comparison ref doesn't resolve, abort:
```
Error: Cannot resolve comparison ref for '$base_branch'. Ensure you have
fetched that branch: git fetch $base_remote $base_branch
```

Check for uncommitted changes (modified, staged, or untracked):
```bash
git status --porcelain
```

If there are uncommitted changes, commit them before proceeding:

1. Show the user what will be committed (the `git status --porcelain` output above)
2. Stage all changes: `git add -A`
3. Create a commit with a descriptive message summarizing the changes. Follow the
   repository's commit message conventions (see recent `git log --oneline`).
4. Report: "Committed changes: <commit message> (<short sha>)"

If the commit fails (e.g., pre-commit hook), display the error and stop.

Generate diff and metadata. The files live in a directory of this worktree, so reviews running in
other worktrees cannot overwrite them. Shell variables do not persist between Bash calls; every
later block derives `review_dir` again. `head.txt` fixes the commit under review for all steps.
```bash
review_dir="$(git rev-parse --git-path ai-review)"
mkdir -p "$review_dir"
: > "$review_dir/delta-diff.patch"   # empty = no delta; filled in Step 4
: > "$review_dir/delta-files.txt"
git rev-parse HEAD > "$review_dir/head.txt"
head_sha="$(cat "$review_dir/head.txt")"
git diff --unified=5 "${comparison_ref}...${head_sha}" > "$review_dir/diff.patch"
git diff --name-status "${comparison_ref}...${head_sha}" > "$review_dir/files.txt"
branch_name=$(git branch --show-current)
```

Fetch the open backlog issues, which the reviewer accepts as tracking next to `TODO.md` rows. The
script never fails the review: without a list it writes `UNAVAILABLE`, and the prompt says what that
means. An issue that this change closes does not track what the change leaves open, so the text with
closing keywords (`Fixes #12`) goes in too: the branch's commit messages, and the title, body and
sidebar links of the open PR, if any. If either cannot be read, the missing text file makes the list
`UNAVAILABLE`. Run this in the same Bash call as the block above; it uses its variables.
```bash
review_dir="$(git rev-parse --git-path ai-review)"
git log --format='%B%n--' "${comparison_ref}..$(cat "$review_dir/head.txt")" > "$review_dir/closing-text.txt" \
    || rm -f "$review_dir/closing-text.txt"
GH_REPO="$base_repo" gh pr view --json state,title,body,closingIssuesReferences --jq 'select(.state=="OPEN")
    | .title, "--", .body, "--", (.closingIssuesReferences[] | "Fixes \(.url)")' \
    > "$review_dir/pr-text.txt" 2> "$review_dir/pr-error.txt" \
    || grep -q "no pull requests found" "$review_dir/pr-error.txt" || rm -f "$review_dir/pr-text.txt"
python3 -I .claude/scripts/backlog.py snapshot --repo "$base_repo" \
    --full .claude/reviews/backlog-issues.md --block "$review_dir/backlog-block.md" \
    --closing-text "$review_dir/closing-text.txt" --closing-text "$review_dir/pr-text.txt"
```

If the diff is empty, report:
```
No committed changes vs ${comparison_ref} to review.
```
Stop.

### Step 4: Handle Re-Review State

Check for existing review state and generate delta diff if applicable. **Validate that the
stored state matches the current branch and base** before reusing — stale state from a
different branch can contaminate re-review context.

**If `--force-fresh` is set**, delete prior state but still seed a new baseline. First
note every P0/P1 in `review-state.json` and its ruling (Step 7, "A reset drops the saved
findings"): the deletion below removes the only saved list of them.
```bash
rm -f .claude/reviews/review-state.json
rm -f .claude/reviews/local-review-latest.md
rm -f .claude/reviews/local-review-previous.md
echo "Force-fresh: deleted all prior review state. Fresh review will seed new baseline."
# Do NOT pass --previous-review or --delta-diff/--delta-changed-files
# DO still pass --review-state, --commit-sha, --base-ref so the fresh run seeds a new baseline
```

**Otherwise**, validate existing review state using the Python validator (single-point
validation that checks schema version, branch/base match, and required finding fields):
```bash
review_dir="$(git rev-parse --git-path ai-review)"
head_sha="$(cat "$review_dir/head.txt")"
if [ -f .claude/reviews/review-state.json ]; then
    # Use the script's validate_review_state() for comprehensive validation
    # Returns: last_reviewed_commit and is_valid flag
    validation_result=$(python3 -I -c "
import importlib.util, sys
spec = importlib.util.spec_from_file_location('openai_review', '.claude/scripts/openai_review.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
_, _, commit, valid = mod.validate_review_state(
    '.claude/reviews/review-state.json', sys.argv[1], sys.argv[2]
)
print(f'{commit}|{valid}')
" "$branch_name" "$comparison_ref" 2>/dev/null || echo "|False")
    last_reviewed_commit=$(echo "$validation_result" | cut -d'|' -f1)
    state_valid=$(echo "$validation_result" | cut -d'|' -f2)

    if [ "$state_valid" != "True" ]; then
        echo "Warning: review-state.json validation failed. Running fresh review."
        rm -f .claude/reviews/review-state.json
        rm -f .claude/reviews/local-review-previous.md
        last_reviewed_commit=""
    fi

    # Only generate delta when state is valid AND commit is an ancestor of HEAD
    if [ -n "$last_reviewed_commit" ] && git merge-base --is-ancestor "$last_reviewed_commit" "$head_sha" 2>/dev/null; then
        # SHA is a valid ancestor — generate delta diff
        git diff --unified=5 "${last_reviewed_commit}...${head_sha}" > "$review_dir/delta-diff.patch"
        git diff --name-status "${last_reviewed_commit}...${head_sha}" > "$review_dir/delta-files.txt"

        # Check if delta is empty
        if [ ! -s "$review_dir/delta-diff.patch" ]; then
            echo "No changes since last review (commit ${last_reviewed_commit:0:7}). Use --force-fresh to re-review."
            # Stop here
        fi
        # State validated and delta generated — preserve previous review for re-review context
        if [ -f .claude/reviews/local-review-latest.md ]; then
            cp .claude/reviews/local-review-latest.md .claude/reviews/local-review-previous.md
            echo "Previous review preserved for re-review context."
        fi
    else
        echo "Warning: Previous review commit is not an ancestor of HEAD (likely rebase). Running fresh review."
        rm -f .claude/reviews/review-state.json
        rm -f .claude/reviews/local-review-previous.md
    fi
fi

# Final cleanup: if delta mode was NOT activated (no delta files generated),
# ensure no stale previous-review file can leak into the fresh review.
# This covers the case where review-state.json is missing entirely but
# local-review-previous.md lingers from a prior run.
if [ ! -s "$review_dir/delta-diff.patch" ]; then
    rm -f .claude/reviews/local-review-previous.md
fi
```

**Important**: Previous review text is ONLY preserved when delta mode is active (delta files
generated and state validated). When delta mode is NOT active — whether because
`review-state.json` is missing, branch/base mismatch, non-ancestor, or `--force-fresh` —
the previous review file is deleted to prevent stale findings from leaking into a fresh
review via `--previous-review`.

### Step 5: Run the Review Script

Build and run the command. Include optional arguments only when their conditions are met:
- `--backend`: pass through from parsed arguments (default `auto`); the script auto-detects
- `--previous-review`: only if `.claude/reviews/local-review-previous.md` exists AND `--force-fresh` was NOT set
- `--delta-diff` and `--delta-changed-files`: only if Step 4 filled the delta files
- `--review-state`, `--commit-sha`, `--base-ref`: always include (even with `--force-fresh`, to seed a new baseline)
- `--context`, `--include-files`, `--token-budget`: pass through from parsed arguments (only meaningful for `--backend api`; ignored under codex)

```bash
review_dir="$(git rev-parse --git-path ai-review)"
python3 -I .claude/scripts/openai_review.py \
    --review-criteria .github/codex/prompts/pr_review.md \
    --registry docs/methodology/REGISTRY.md \
    --diff "$review_dir/diff.patch" \
    --changed-files "$review_dir/files.txt" \
    --backlog-block "$review_dir/backlog-block.md" \
    --output .claude/reviews/local-review-latest.md \
    --branch-info "$branch_name" \
    --repo-root "$(pwd)" \
    --backend "$backend" \
    --context "$context_level" \
    --review-state .claude/reviews/review-state.json \
    --commit-sha "$(cat "$review_dir/head.txt")" \
    --base-ref "$comparison_ref" \
    [--previous-review .claude/reviews/local-review-previous.md] \
    [--delta-diff "$review_dir/delta-diff.patch"] \
    [--delta-changed-files "$review_dir/delta-files.txt"] \
    [--include-files "$include_files"] \
    [--token-budget "$token_budget"] \
    [--full-registry] \
    [--model <model>] \
    [--timeout <seconds>] \
    [--dry-run]
```

Always pass `--backend "$backend"` (where `$backend` is the parsed value, defaulting
to `auto`). The script handles auto-detection internally; forwarding the flag means
explicit `/ai-review-local --backend codex` and `/ai-review-local --backend api`
choices are honored end-to-end. Without forwarding, the user's `--backend` selection
would be silently ignored.

Note: `--force-fresh` is a skill-only flag — it controls whether delta diffs are
generated in Step 4 and is NOT passed to the script.

**Reasoning model handling:** If the model starts with `gpt-5.4`/`gpt-5.5`/`gpt-5.6`/`gpt-6`, contains `-pro`, or starts with
`o1`/`o3`/`o4` (e.g., `gpt-6.2-sol`, `gpt-6-astra`, `gpt-5.4-pro`, `o3`, `o4-mini`):
- The script auto-resolves `--timeout` to 900s for reasoning models when omitted, so
  no extra flag is required unless overriding
- Run the Bash command with `run_in_background: true` (bypasses the 600s Bash tool timeout cap)
- After the background command completes, continue to Step 6

**Exit code 3 (api backend): possible secrets.** Nothing was sent, and `--dry-run` did not show the
prompt. The script lists the files and a prompt id. Use AskUserQuestion:
```
Warning: Potential secrets detected in the upload to OpenAI:
- <list filenames>

Options:
1. Abort - review and remove secrets before retrying
2. Continue - I confirm these are not real secrets
```
On abort, stop. On continue, run the same command again with `--secrets-confirmed <prompt id>`. The id
covers the exact prompt, so if any file changed in between, the script asks again.

If `--dry-run`: display the prompt output and stop. Report the estimated token count,
backend, and model that would be used. Cost estimate is shown only for the api
backend (codex doesn't expose token counts up front).

If the script exits non-zero, display the error output and stop.

### Step 6: Display the Review

Read and display the full contents of `.claude/reviews/local-review-latest.md`.

### Step 7: Summarize Findings and Offer Next Steps

**When called from `/address-ci-review`**, do everything in this step except the questions: return
the findings summary and the rulings, offer no menu, and let that command decide what happens next.
Its limits on ruling a P0 or P1 non-blocking apply in place of the wider ones here.

Parse the review output to extract ALL findings. For each finding, capture:
- Severity (P0/P1/P2/P3)
- Section (Methodology, Code Quality, etc.)
- One-line summary of the issue
- Whether it sits under a heading that begins "Pre-existing defects" (the review's
  list of defects that predate this change and that the change does not rely on).
  Read this from the review text. The script's `pre_existing` mark in
  `review-state.json` only keeps such a finding open across rounds; it comes from a
  line matcher and exempts nothing. When it is not clear which section a finding
  sits in, treat it as a main finding.

**The review's overall assessment is not the gate.** Every P0/P1 finding gets a ruling
under CONTRIBUTING.md "AI review: what blocks a merge": verified by running it, then
either fixed in this change (caused, worsened, relied on, taught or pinned by it) or
ruled non-blocking (input the contract does not guarantee, a small discrepancy that
needs a constructed input, or pre-existing), then tracked, or stated in the PR without an issue, as
CONTRIBUTING.md "What deserves an issue" says. Findings under the
"Pre-existing defects" heading keep their severity but start out in the non-blocking
group. Each is still verified first.
For a finding marked "tracking not checked", look the item up with `python3 -I .claude/scripts/backlog.py
list --repo igerber/diff-diff --find "<words>"`, and check that this change does not close the issue
(a closing keyword, or a link in the open PR's Development sidebar).

Note: The script handles writing `review-state.json` automatically (finding tracking
across rounds). The skill does NOT need to write JSON — just pass `--review-state`
and `--commit-sha` to the script.

Present a **findings summary** showing every finding, grouped by severity:

```
## Review Summary: <assessment emoji and label>

### P0 — Blockers
1. [Methodology] <one-line summary> — <file:line>
2. [Security] <one-line summary> — <file:line>

### P1 — Needs Changes
1. [Code Quality] <one-line summary> — <file:line>

### P2 — Should Fix
1. [Documentation] <one-line summary> — <file:line>

### P3 — Informational (no action required)
1. [Maintainability] <one-line summary> — <file:line>
2. [Tech Debt] <one-line summary> — <file:line>

### Pre-existing defects (not introduced by this change)
1. [P1] <one-line summary> — <file:line>
```

Findings under the review's "Pre-existing defects" heading go in the last group only,
with their severity shown inline, never in the P0/P1 groups. Omit severity groups that
have zero findings. The full review with details is already
displayed in Step 6 — this summary helps the user quickly assess what needs attention.

**In every round, rule on the pre-existing P0/P1 findings the review lists, in that
round.** Read them from the review text (the section under its "Pre-existing defects"
heading, however that heading is written). For each one, verify it first, as for any
P0/P1 finding:
- It does not reproduce: close it with the evidence in this round's summary. No
  row or issue.
- It is confirmed and the change does not cause, worsen or rely on it: CONTRIBUTING.md "What
  deserves an issue" decides. If it gets one, confirm that its `TODO.md` row or backlog issue
  exists, or file the issue. If not, note the reason for the PR description. List it in the
  summary either way. New `TODO.md` rows fail CI.
- It is confirmed and the change does cause, worsen or rely on it: it is a main finding
  whatever heading it sits under, and is fixed in this change.

Report the ruling in this round's summary. Do not leave this for the round that
submits: a later review may not repeat the finding.

**Before any option that submits** (the clean-review menu included), list every P0/P1
finding in `review-state.json`, from every round and whatever its status, and state the
ruling for each: fixed in this change (say which change fixed it), non-blocking and
tracked (name the `TODO.md` row or the issue), non-blocking and not filed (the reason, which goes
in the PR description), or did not reproduce (the evidence). A finding with
no ruling yet gets one now. Do not offer submission while a P0/P1 finding lacks a
ruling or a fix it requires is not in.

`addressed` in the state file is not a ruling. It means only that the latest review did
not repeat the finding. That also happens to a finding that was left for manual
handling and never fixed, and to a pre-existing finding under a heading the script's
line matcher does not recognise (an underlined or bold heading, a section with a code
example in it). The state file lists the findings; it does not record rulings, which
are reported to the maintainer with the PR.

**A reset drops the saved findings.** `--force-fresh`, a rebase (the last reviewed
commit is no longer an ancestor of HEAD) and a failed state validation all delete
`review-state.json` in Step 4. Nothing preserves the earlier rounds' findings or their
rulings (known limit, tracked in `TODO.md`). Before a reset you choose (`--force-fresh`,
a rebase), list every P0/P1 in the state file with its ruling, or "no ruling yet", and
bring that list to this check by hand: a P0/P1 from before the reset still needs its
ruling, even when the fresh review does not repeat it.

Then use AskUserQuestion, tailored to the severity:

**If no findings at all** (clean review):
```
Review passed with no findings. Suggested next steps:
- /submit-pr — commit and open a pull request
```

**When any P0/P1 finding sits in the main findings** (whatever the assessment label):
```
Options:
1. Verify and rule on each P0/P1 finding, then enter plan mode for those the change must fix (Recommended)
2. Re-run with --full-registry for deeper methodology context
3. Skip — I'll address these manually
```

Report the ruling for every P0/P1 finding (fix in this change / non-blocking and
tracked / non-blocking and not filed / did not reproduce, with the evidence). The change is ready to submit when
every P0/P1 finding has a ruling and none that the change must fix is open, even if
the assessment label is still ⚠️ or ⛔.

**Once the rulings are in and no P0/P1 finding is one the change must fix** (each was
ruled non-blocking and tracked or not filed, or did not reproduce), offer submission in the same
round; do not wait for a review with no P0/P1:
```
Every P0/P1 finding has a ruling and none requires a fix in this change.
Options:
1. Proceed to /submit-pr
2. Address the remaining P2/P3 findings first
```
When a ruling does require a fix, make it and re-run the review; this menu applies
to the new round's findings.

**With P2/P3 findings only in the main findings** (after the check above):
```
Options:
1. Address findings before submitting
2. Skip — proceed to /submit-pr
```

**If user chooses to address findings**: Parse the findings from the review output.
The review context is already in the conversation. Start addressing the findings
directly — for P0/P1 issues use `EnterPlanMode` for a structured approach; for P2/P3
issues, fix them directly since they are minor.

After fixes are committed, the user re-runs `/ai-review-local` for a follow-up review.
On re-review, the script automatically activates delta-diff mode (comparing only
changes since the last reviewed commit) and shows a structured findings table
tracking which previous findings have been addressed.

### Step 8: What Stays on Disk

The files in `review_dir` are overwritten by the next run, so there is nothing to delete.

Note: `.claude/reviews/review-state.json` is preserved across review rounds (it
tracks the last reviewed commit and findings). It is cleaned up when the user
runs `--force-fresh` or when a rebase invalidates the tracked commit.

## Error Handling

| Scenario | Response |
|---|---|
| `OPENAI_API_KEY` not set (non-dry-run) | Error with setup instructions (see Step 2) |
| Script file missing | Error suggesting it should be checked in |
| No committed changes | Clean exit with message |
| Script exits non-zero | Display stderr output from script |
| Previous review file missing on re-run | Script warns and continues as fresh review |
| User aborts due to uncommitted changes | Clean exit |
| No changes since last review (empty delta) | Report and stop, suggest `--force-fresh` |
| Rebase invalidates last reviewed commit | Warn, delete stale state, run fresh review |
| `review-state.json` schema mismatch | Script warns and starts fresh |

## Examples

```bash
# Auto-detect backend (codex if installed + logged in, else api). Default flow.
/ai-review-local

# Force the agentic codex backend (matches CI quality)
/ai-review-local --backend codex

# Force the fast api backend (single-shot; metered at the `PRICING` rates in openai_review.py — `--backend api --dry-run` prints the estimate for your diff)
/ai-review-local --backend api

# Api backend, minimal context (diff plus the review context; no source files)
/ai-review-local --backend api --context minimal

# Api backend, deep context (changed files + imported files)
/ai-review-local --backend api --context deep

# Api backend, extra context files
/ai-review-local --backend api --include-files linalg.py,utils.py

# Preview the compiled prompt without invoking the chosen backend
/ai-review-local --dry-run

# Force a fresh review (ignore previous review state)
/ai-review-local --force-fresh

# Different model with full registry
/ai-review-local --backend api --model gpt-4.1 --full-registry

# Deep api review with reasoning model (10-15 min; the estimate is the <=272K-input tier only)
/ai-review-local --backend api --model gpt-5.4-pro --token-budget 500000 --context deep
```

## Notes

- This skill does NOT modify source files — it only generates temp files and
  review artifacts in `.claude/reviews/` (which is gitignored). It may also
  create a commit if there are uncommitted changes (Step 3).
- **Context levels** (api backend): By default (`standard`), the full contents
  of changed `diff_diff/` source files are sent alongside the diff. This catches
  "sins of omission" — code that should have changed but wasn't (e.g., a wrapper
  missing a new parameter). Use `--context deep` to also include files imported
  by changed files as read-only reference. Codex backend ignores `--context`
  (it loads files agentically as needed).
- **Delta-diff re-review**: When `review-state.json` exists from a previous run,
  the script automatically generates a delta diff (changes since the last reviewed
  commit) and focuses the reviewer on those changes. The full branch diff is
  included as reference context. Use `--force-fresh` to bypass this. Applies to
  both backends.
- **Finding tracking**: The script writes structured findings to `review-state.json`
  after each review. On re-review, previous findings are shown in a table with
  their status (open/addressed), enabling the reviewer to focus on what changed.
- **Cost visibility** (api backend): The script shows estimated cost before the
  API call and actual cost (from the API response) after completion. Codex
  backend doesn't expose token counts; cost depends on your `codex login` mode
  (subscription unmetered within plan, API key metered).
- Re-review mode activates automatically when a previous review exists in
  `.claude/reviews/local-review-latest.md`
- The review criteria are adapted from `.github/codex/prompts/pr_review.md` (same
  methodology axes, severity levels, and anti-patterns) but framed for local
  code-change review rather than PR review
- The CI review (Codex action with full repo access) remains the authoritative final
  check — local review is a fast first pass to catch most issues early
- **Data transmission**: In non-dry-run mode:
  - **api backend**: this skill transmits the unified diff, changed-file
    metadata, full source file contents (in standard/deep mode), import-context
    files (in deep mode), selected methodology registry text (always including the
    "Numerical conventions" section), `docs/input-contract.md`, the titles of open
    backlog issues, and prior review context (if present) to OpenAI via the Responses API.
  - **codex backend**: the compiled prompt (criteria + diff + previous review)
    is piped to `codex exec`'s stdin, and Codex itself reads additional repo
    files agentically (read-only sandbox) and talks to OpenAI iteratively. A
    one-off stderr notice surfaces obvious sensitive-filename matches before
    invoking codex (see "Surface area" above) — informational only.

  Use `--dry-run` to preview the compiled prompt without invoking either backend.
- This skill pairs naturally with the iterative workflow:
  `/ai-review-local` -> address findings -> `/ai-review-local` -> `/submit-pr`
