# Codex Reviewer Comparison Harness

A small local tool for deciding whether to upgrade the Codex PR reviewer (e.g.
`gpt-5.5 → gpt-5.6-sol`) **before** it goes live. It runs the control and
candidate arms over a corpus of real diff-diff review cases, saves each arm's
raw review, and emits a side-by-side bundle you (or an LLM) read into a
caught / missed / false-positive table — optionally **blinded** (arm identities
stripped) so graders can't favor a model.

**Status:** harness supports N-arm matrices (current config: a 7-arm file).
2026-10 campaign 1 was `--configs B,E --k 2`, control gpt-5.6-sol vs candidate
gpt-6-astra: mechanical NO-GO (one regression; rule archived as
`campaigns/2026-10-gpt6-DECISION_RULE.md`). Campaign 2 is `--configs B,F --k 2`,
the same control vs candidate gpt-6.1-sol: mechanical PARITY, accepted as GO by
the user, so gpt-6.1-sol @ xhigh is production (CI + local + plan-review) and arm
F carried role=control (`campaigns/2026-10-gpt61sol-VERDICT.md`). Campaign 3
(2026-11, `--configs F,G --k 2`) compared that control against candidate
gpt-6.2-sol, both on codex-cli 0.172.0: gpt-6.2-sol is not reachable on
0.162.1, so the control was re-sampled on the new CLI rather than taken from
the campaign-2 grades (campaign 2's rule archived as
`campaigns/2026-10-gpt61sol-DECISION_RULE.md`). Outcome: mechanical DEFINITIVE
GO, accepted by the user, so gpt-6.2-sol @ xhigh is production (CI + local +
plan-review) and arm G carries role=control
(`campaigns/2026-11-gpt62sol-VERDICT.md`). Per-arm repeat
counts, blinded grading sealed to the run artifacts, a post-unblinding
session-log audit and a mechanical verdict CLI. Local-only — not wired to CI.
The go/no-go rule is pre-registered in `DECISION_RULE.md`; the grader-facing
rubric is `GRADING_RUBRIC.md` (graders never see the rule or any campaign
history). On codex-cli 0.162.1 the ChatGPT-account `codex login` accepts the
gpt-6 Sol tier (the 0.153.4 rejection that parked a cheaper-tier arm no longer
holds), which is what makes campaign 2 possible.

## Why this exists

An early reviewer update regressed by *missing real issues*, and it changed the
model **and** the prompt at once — so the cause couldn't be isolated. This harness
keeps upgrades empirical: vary **only** the declared treatment fields, reproduce
the CI invocation faithfully, and compare every arm on the same cases.

## Layout

```
tools/eval_core/         # shared engine: models, store, runner, compare (+ blinding)
tools/reviewer-eval/
├── run_eval.py          # CLI: verify-corpus · smoke · run · compare · audit · verdict
├── reviewer_verdict.py  # mechanical gates + binding/protocol guards (DECISION_RULE.md as code)
├── reviewer_audit.py    # session-log audit: the ONE leak-marker list (LEAK_RULES) + coverage classes
├── run_cross_lab.py     # CLI of the cross-lab harness (last section)
├── cross_lab/           # its sandbox, clones, local prompt, runners, preflight and estimates
├── adapters/            # diff-diff bindings: ci_prompt, codex_reviewer (+ isolated CODEX_HOME), corpus_loader, worktree (+ git_provenance)
├── config/configs.json  # the arms (one role=control) + declared treatment_fields
├── DECISION_RULE.md     # pre-registered gates (grader rubric is separate)
├── GRADING_RUBRIC.md    # grader-facing: definitions, LEAK? flag, marker list, output JSON
├── campaigns/           # archived rules + verdicts (2026-07-gpt56-*, 2026-10-gpt6-*, 2026-10-gpt61sol-*, 2026-11-gpt62sol-*)
└── corpus/              # cases/{s1_synthetic, s2_historical, s3_negative, s4_missed} + schema + synonyms
```

The engine lives in `tools/eval_core/` (shared across eval harnesses; this tool
was its first consumer) — generic glue with no diff-diff coupling.

## Usage

```bash
# 1. Verify the corpus materializes (no codex; fast)
python tools/reviewer-eval/run_eval.py verify-corpus

# 2. Smoke test (1 case, first real codex call) for the CONTROL only. Bare
#    `smoke` exercises the role=control arm (derived from configs.json; after
#    the 2026-11 swap that is G = gpt-6.2-sol, production). A registered
#    candidate's first corpus run is the campaign itself (pre-registration by
#    construction); `smoke` REFUSES a registered candidate arm other than the
#    control or a former control, and `run` accepts one only as the exact registered campaign shape
#    below; each campaign registers its own (control, candidate) pair before
#    its first dispatch. A review runs 2-15 min.
python tools/reviewer-eval/run_eval.py smoke

# 3. Full matrix — k=2 repeats on control vs candidate (one run = one experiment;
#    the 2026-11 campaign-3 shape, now complete - a new campaign uses its own subdir)
python tools/reviewer-eval/run_eval.py run --subdir gpt62sol --configs F,G --k 2

# 4. Emit the side-by-side bundle to grade (+ the identity-stripped, sealed one)
python tools/reviewer-eval/run_eval.py compare --subdir gpt62sol --blinded

# 5. After unblinding: the session-log audit (outputs go OUTSIDE the repo or
#    under the gitignored runs/ — a root-level file dirties the tree and trips
#    the identity guard) and the mechanical verdict (PROVISIONAL without
#    --audit-hits, DEFINITIVE with it). DEFINITIVE also needs a valid exposure
#    history: this checkout's campaign ledger and frozen ref must be the
#    campaign's own. The F,G example below is a COMPLETED contrast, so re-running
#    it in a fresh checkout yields 44 reviews and a NON-mechanical verdict even
#    with --audit-hits (reviewer_verdict.COMPLETED_CAMPAIGNS); a new campaign
#    registers its own contrast first.
python tools/reviewer-eval/run_eval.py audit --subdir gpt62sol -o /tmp/<scratch>/hits.json
python tools/reviewer-eval/run_eval.py verdict --subdir gpt62sol --grades <reconciled.json> \
    --control F --candidate G [--audit-hits /tmp/<scratch>/hits.json] [--expect-head <sha>]
```

Run artifacts and the bundles land under `runs/` (gitignored). `--blinded` also
writes `comparison.blinded.md` (with a visible Bundle ID graders copy into their
table) plus a sealed `blinding.json` (the label→arm mapping, `bundle_id`,
`run_ids_sha`, `artifacts_sha`, `rubric_sha256`, `prompt_sha256`) — graders
read ONLY the blinded bundle; `verdict` re-derives every binding and refuses a
grades file, bundle, hits file or artifact set that drifted.

Every harness codex call runs under an **isolated `CODEX_HOME`** that mirrors
CI's codex-action home (the credential plus `sandbox_mode = "read-only"` and
`approval_policy = "never"`; no MCP servers, hooks or memories; codex's default
features otherwise, except `apps = false`, which turns off the ChatGPT-account
app connectors that CI's API-key login does not have - see the comment on
`ISOLATED_CONFIG_TOML`). Progress during a run: read `done:`/`INFRA` lines from
stdout and count artifact files; the manifest exists from the START of an
attempt as a `{"failed": true}` marker and is replaced only at the end.

### Provenance, sealing and the audit

Each artifact's `usage` records the seven `git_provenance` keys sampled when
its review started (`repo_head_sha`, `repo_tree_sha`, `repo_dirty`,
`repo_branch`, `repo_common_dir`, `repo_worktree_paths`, `repo_ref_names`),
its absolute `worktree_dir`, the isolated `codex_home_path` /
`codex_home_isolated` flag, and `session_commands` (the shell command lines
codex executed, parsed from its stderr by `openai_review.call_codex`, with
start/exec/other-event counts and a truncation flag). The manifest records the
same seven keys at write time plus aggregates (`run_head_shas`,
`run_head_missing`, `run_dirty_any`, `run_marker_mismatch`, `run_not_isolated`)
and `artifacts_sha`, which seals the artifacts the moment `run` exits.
`compare --blinded`, `audit` and `verdict` refuse unless the working tree is
clean, carries no ignored file under a registered surface, and sits at the
manifest's HEAD and tree sha (engine identity = tree identity).

A campaign runs on a FROZEN PR HEAD; any push voids it, and a voided campaign
is re-run into a FRESH subdir (`gpt6-r2`, ...) with a matching local tag
(`campaign-gpt6-r2`), never the old subdir. The campaign-global
`runs/campaign-ledger.jsonl` records every dispatch of the registered contrast
(first record = frozen exposure revision); `verdict` labels a re-exposure or a
post-exposure registered-surface change (beyond the single `CALL_TIMEOUT_S`
line) as RE-REGISTERED and non-mechanical. Stop conditions are enforced by
`run` through the append-only `runs/<subdir>-attempts.jsonl` (a START record
before dispatch, an END record with the per-cell failures and the OK cells'
artifact hashes after, aborted attempts included): at most 3 reruns after the
first attempt, a (case, arm, repeat) that times out in 2 consecutive attempts
stops the campaign, and a rerun that would re-dispatch any cell an earlier
attempt recorded OK is refused (all before any codex call). `run` also holds
an exclusive per-subdir lock (`runs/<subdir>.lock`) for the whole attempt, so
a concurrent `run` into the same subdir is refused rather than interleaved.

**Answer-key exposure (accepted, both arms equally):** cases are materialized
as detached worktrees INSIDE the checkout, sharing its object DB and refs, so a
reviewer with a shell can reach fix commits, the corpus and sibling run
artifacts. Review worktree leaves are salted opaque hashes (no case or arm id in
any path). The grading rubric's marker-based `LEAK?` flag (verifier-confirmed
leaks VOID the cell and contest the gate) plus the NON-gating post-unblinding
session-log audit (`audit`; informational, over-matching by design, best-effort
because codex's default non-shell channels such as web search leave no shell
trace - on codex-cli 0.162.1 and 0.172.0 BOTH arms web-search routinely, so expect most
cells `unaudited` and the audit vacuous; accepted by user decision, see
`DECISION_RULE.md`) cover this campaign; OS-level isolation is a TODO.md row.

## How scoring works

Each arm produces a raw markdown review. `compare` collates, per case, the
ground-truth bugs followed by every arm's **raw** review (plus a grading
instruction pointing at `.github/codex/prompts/pr_review.md` for the severity
rubric all arms were given). An LLM — a subagent, or you in-conversation —
reads that bundle top-to-bottom and fills the caught / missed / FP table. No
regex parsing of review prose: free-form, model-specific output (models format
findings differently) is read directly. For the grader protocol (definitions,
the `LEAK?` flag, the output JSON) see `GRADING_RUBRIC.md`; for the gates,
reconciliation and the pre-registered decision rule see `DECISION_RULE.md`.

## What faithful reproduction means

The candidate is measured the way CI will run it: `adapters/ci_prompt.py`
rebuilds the CI prompt (the **current** `pr_review.md` — the prompt under
validation, identical for all arms; deliberately NOT base-sourced, see
`adapters/ci_prompt.py` — + `git diff --name-status` +
`--unified=5` with the same pathspec exclusions; REGISTRY is **not** inlined —
Codex reads it from the worktree), `adapters/worktree.py` materializes each case
in a detached worktree, and `adapters/codex_reviewer.py` reuses the production
`openai_review.call_codex` with byte-identical flags. The runner asserts the
Codex CLI version is identical across arms and that the arms differ only in the
declared `treatment_fields` (model, and for the gpt-5.6 matrix also effort),
each arm in a clean single-field contrast.

## Corpus strata

- **S1 synthetic** — injected bugs (revert a real fix). Sanity floor.
- **S2 historical** — real PR states just before a confirmed bug was caught.
- **S3 negative** — clean PRs (precision controls; any finding above the case's `allow_severities` = false positive).
- **S4 missed** — real bugs the AI reviewer *missed* (the failure-mode probe).

## Known limitations

- **`run_eval.py` measures the CI prompt only.** Every arm runs `ci_prompt.build_ci_prompt`.
  The local `/ai-review-local` path compiles a different prompt
  (`openai_review.compile_prompt`), and a model can use its tools differently
  under it: in the 2026-11 pre-registration probes gpt-6.2-sol ran no shell
  command at all under the local prompt (3 of 3 off-corpus reviews) while
  reading the checkout normally under the CI prompt. The cause was a sentence
  the local adaptation added for the api backend ("no shell access in this
  path") that also reached the codex backend; it is api-only now. The
  cross-lab harness (below) runs the local prompt.
- **Tutorial-notebook cases are supported with CI-equivalent context.** CI
  special-cases only `docs/tutorials/*.ipynb`: it excludes them from the diff *and*
  appends a sanitized `<notebook-prose>` block extracted via
  `tools/notebook_md_extract.py`. The harness reproduces both (same per-output /
  per-notebook / aggregate caps, fail-soft extraction, truncation marker,
  zero-extracted fallback, close-tag sanitization — see
  `ci_prompt.build_notebook_prose_block`). Documented divergence: the extractor is
  sourced from the current repo rather than each case's base SHA (same rationale as
  `pr_review.md` sourcing). Non-tutorial `.ipynb` ride the normal diff path, exactly
  as CI handles them.
- **The list of backlog issues is frozen.** CI fetches the open issues from GitHub; the harness
  renders `corpus/backlog_issues.json` (no issues) with the same script and never contacts
  GitHub. A case can name its own file, or `unavailable`, in `fixture.backlog_issues`.
- One `run` invocation = one experiment (run all arms together; `--k-per` covers
  per-arm repeat counts). `compare` reads the per-run manifest
  (`runs/<subdir>-manifest.json`), so rerunning into the same `--subdir` with a
  changed model **replaces** the comparison rather than mixing the old and new runs.
- Blinding is best-effort: on a MIXED-k matrix the repeat counts partition arms
  into {k=2} vs {k=1} groups (an equal-k matrix such as the 2026-10 B/E run is a
  clean blind), and the sanitizer can't catch every conceivable self-reference.
  Graders are instructed to grade on content, never on guessed identity (see
  `GRADING_RUBRIC.md`).

## Cross-lab harness

`run_cross_lab.py` runs the *local* review prompt on models of several labs, each with its own program.
[CROSS_LAB_DESIGN.md](CROSS_LAB_DESIGN.md) says why and how the results will be used. It needs a Mac.
Nothing has been scored with it.

```bash
python run_cross_lab.py setup          # copies the installed programs to /Users/Shared/ddr/tools
python run_cross_lab.py login-agy      # once, in your own terminal: signs in to agy for reviews
python run_cross_lab.py check-cases    # builds all cases; no model
python run_cross_lab.py preflight      # stage A: does the sandbox hold? no model
python run_cross_lab.py estimate preflight-b     # cost and time, and an id that the maintainer approves
python run_cross_lab.py preflight-b --approved ID   # stage B: one short session per arm
python run_cross_lab.py estimate trial && python run_cross_lab.py trial --approved ID
python run_cross_lab.py estimate run && python run_cross_lab.py run --approved ID
python run_cross_lab.py costs          # all attempts, failed ones included
```

- **A review can reach only the hosts of its own vendor** that `cross_lab/arms.json` lists: for the model, the
  login and the account. Everything else is refused, GitHub included. Stage A tries a push to GitHub and a call of its
  API outside the sandbox, where they must work, and inside, where they must be refused. Commands that
  call a model refuse to start unless stage A passed with exactly the same files, programs, tools and rules.
- **An approved id works once,** and only for the sessions that the estimate listed, with the same case
  files and programs. Every commit of a case has to be on `origin/main`, which is
  compared with GitHub's main before the first session, and the files
  of the corpus have to be as they are there. A resume needs a new
  estimate.
- **Every attempt is kept** in `/Users/Shared/ddr/results/attempts`: the transcript with login values
  replaced, the tokens, the cost at API prices and the hosts it asked for (by name only where the harness
  knows the host, because a review could put its login into a name). A review counts only with the
  right model and effort, a final answer and no web call. The folder of a review, which holds a copy of
  the login, is deleted however it ends.
- **Changing a harness file** makes the preflight and all saved reviews out of date, on purpose.
- **Logins:** Codex uses the login of this account, without the token that renews it, so a review can neither
  end nor replace the real login. A run does not start if the login would end before it. Claude Code needs `claude setup-token`, saved in
  `~/.claude-eval-token` with mode 600. `login-agy` signs in to `agy` inside the sandbox and saves that
  login in `~/.agy-eval-login`, so the keychain stays closed. Each review gets a copy that lasts just
  under an hour and cannot be renewed. Turn "Enable Telemetry" off in the `/config`
  of `agy`: that choice is stored with the Google account, and the harness cannot check it.

**Trial of 2026-12-25:** one review per arm of merged pull request 841, which is not a corpus case. It says what
a review costs, not how good it is.

| Arm | Cost at API prices | Minutes | New input | Cached input read | Output |
|---|---|---|---|---|---|
| control | $0.53 | 5 | 118K | 1.7M | 12K |
| opus | $2.36 | 17 | 161K | 1.9M | 35K |
| neon | $3.34 | 19 | 303K | 7.2M | 91K |
| carbon | $4.32 | 19 | 288K | 7.7M | 82K |

The trial ran on commits before the final one and found three faults, all fixed since. A record of a refused
command stopped the reading of the first Opus review, which was lost. `agy` was refused its own tool for
reading files, so neon and carbon read them with shell commands. Of an Opus review with two results, only
the second was kept; its figures above are computed from the saved transcript.

**The 11 public cases, 2026-12-25 and 26:** one review per arm and case, all on commit `b8db4656`. All 44 reviews
count: right model and effort, the same prompt for every arm of a case, no web search that went through, and no
host reached other than the vendor's own. The findings were not graded, so this says nothing about which model
reviews better.

| Arm | Cost at API prices, sum | Per review, mean (range) | Minutes, median (range) | Cut off by a usage limit |
|---|---|---|---|---|
| control | $4.81 | $0.44 ($0.17 to $0.70) | 4.5 (2.1 to 7.1) | 0 |
| opus | $16.97 | $1.54 ($0.37 to $2.93) | 5.2 (0.8 to 20.7) | 0 |
| neon | $24.77 | $2.25 ($0.86 to $3.49) | 8.8 (3.2 to 15.0) | 8 |
| carbon | $41.45 | $3.77 ($0.91 to $5.96) | 15.7 (4.0 to 21.0) | 7 |

- **Google AI Pro was too small for this.** Neon and Carbon share one limit. About $14 of reviews at API prices used up
  five hours of it, and the weekly limit followed on the second day. The 15 reviews that were cut off had to be
  repeated; what they had used is not in the table and comes to about $23, from the
  tokens recorded until the cut-off at the same prices. Two of them stopped within seconds, without any tokens.
- **The top Google plan was enough for the last 12 reviews.** They ran in 51 minutes and used about a fifth of its five-hour
  limit and 6% of its weekly one.
- Four reviews ran at a time, except for one resume with two at a time.

Limits:

- A reviewer's shell commands can reach the vendor's own model host and read the login copy of that review.
- For `agy` that includes `www.googleapis.com`, which it needs for a check of the account and which serves
  other Google services too. The proxy sees the name of a host, not what is asked of it.
- `agy` may wait for connections on local ports, because it does not start otherwise. It cannot connect to
  any local port but the proxy's.
- `agy` may open terminals of its own, because it runs every shell command in one. The other terminals of
  the account stay closed.
- `agy` always loads `AGENTS.md`, `GEMINI.md` and `.agents/`. A case with one of them is refused.
- The leak search finds the key's own words and not a paraphrase. The two synthetic public cases delete a
  comment that explains their bug, and the base version of `s1-cs-dr-plugin-se` describes it in
  `CHANGELOG.md` and a test. The public cases only test the runners, so that is accepted. Scored cases need
  the check by two models in section 4 of the design.
- `--corpus` reads cases outside git, for `check-cases` only.
