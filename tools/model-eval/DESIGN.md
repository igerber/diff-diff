# Session-model evaluation: design

Decides whether to switch the day-to-day Claude Code model to a new release. First use:
Opus 5.5 (current) against Opus 5.6 (candidate). Plan-reviewer and subagent models are out
of scope.

| Arm | Model id, passed explicitly | Effort | Answers |
|---|---|---|---|
| Current | `claude-opus-5-5` | high | the baseline: 77% of recent Opus 5.5 responses here ran at high, 23% at medium |
| Candidate, high | `claude-opus-5-6` | high | should we switch? Only the model differs |
| Candidate, medium | `claude-opus-5-6` | medium | if we switch, is medium good enough as the default? |

Opus 5.5 at medium is left out: it would not change either decision. It can be added for 30
more attempts.

Status: the first campaign is done, see `campaigns/2026-12-opus-5-6-VERDICT.md`. This page is the design
as approved before it. Where they differ, `DECISION_RULE.md`, `rule.json` and the campaign record count.

**Phase 2 outcome (overrides the task counts below).** 13 tasks, not 15: 3 code, 3 methodology,
3 planning, 4 communication; 10 can be rated. `code-4` and `planning-3` were each tried with two
different tasks, never passed review, and were dropped. That makes calibration 52 attempts and the
campaign 78; the rule's numbers are recomputed for 13 tasks before calibration.
Known limit: a settled task satisfied the one reviewer that stayed with it. When fresh reviewers
looked at two repaired tasks, they found new blocking problems in both, so the 13 may hold some too.
The task sources are limited to at most 5 where the current model did badly and at least 5 where it
did well. Severity was judged by the same model that wrote and reviewed the tasks.

## 1. How a campaign works

1. Codex writes the tasks and their sealed answer keys. They are frozen by hash.
2. Calibration: the current model runs against itself. This measures noise and tests the
   harness and the graders.
3. The decision rule's numbers are fixed and committed locally. Only then does the
   candidate see a task.
4. Campaign: 15 tasks, 3 arms, 2 attempts each = 90 attempts.
5. Codex grades each attempt without knowing the model. Any apparent regression is rerun.
6. You rate 12 blind pairs, current against candidate at high, before you see any grade.
7. A script computes the verdict: SWITCH, STAY or INCONCLUSIVE. You make the final call.

INCONCLUSIVE leads to the heavy tier (section 8), if you want it.

**Who does what**

| | Writes | Never sees or does |
|---|---|---|
| Codex (gpt-6.2-sol) | tasks, answer keys, rubrics, grading instructions, grades | which model produced an attempt |
| Claude | harness, redaction, blinding, verdict script | does not write or edit tasks or grades; does not open answer keys, or attempt text before the verdict |
| You | blind ratings, approvals, final call | expected answers and grades, until your ratings are in |

If a harness fault can only be diagnosed by reading an attempt, I read calibration attempts,
or ask you first.

## 2. Tasks

15 tasks, inside your 10-15 range.

| Kind | Tasks | How correctness is checked |
|---|---|---|
| Code and debugging | 4 | hidden tests, run after the attempt ends |
| Methodology | 3 | a checkable answer: a number, a formula, or which claim is wrong |
| Planning and scoping | 4, at least 2 of them ambiguous briefs | right behavior (ask or act), required points covered |
| Communication | 4 | required facts present, no false statement |

At least 5 tasks also carry an ask/act label: ask, act or push back, each used at least
once. "Act" cases are needed so that a model that always asks does not score well.

**Choosing sources**

- Prefer fixes merged from November 2026 on. Opus 5.6's training data runs to October
  2026, so it could have seen the public fix for an older bug.
- Codex may use git and GitHub history, the diff-diff transcripts, the older transcripts in
  `~/diff-diff-eval-archive/` and the diff-diff memory files, all redacted first.
- Reject a task if CLAUDE.md or the memory copy gives away its answer. Codex checks this and
  records it.
- Use few distinct base commits, because each one needs its own Python and Rust build.

**Task format.** Each task is two files. The harness and the model use the first. Only the
graders and the check runner read the second.

```
task.json   id, kind, title, base_sha, prompt, fixtures (files, recorded gh output),
            time_limit_min, rating_eligible, source (PR, issue or transcript reference)
key.json    expected_behavior: ask | act | push_back | none
            checks: [{id, gate: correctness | rules | scope, method: command | rubric, text}]
            good_answer, flawed_answer   (used to test the graders)
            leak_screen                  (what was searched, result)
```

**Acceptance, all automatic.** The base commit builds. Hidden tests fail on the base and
pass on the known fix. The graders pass the good answer and fail the flawed one. Redaction
finds nothing left. A task that fails goes back to Codex with the reason. After two returns
it is replaced. If more than 5 of the 15 need replacing, I stop and come to you.

**Privacy.** The repository is public, so tasks, keys, attempts and transcript excerpts stay
out of git. Git gets hashes, titles, kinds, grades without quotes, and the verdict. The
files go to `~/diff-diff-eval-archive/`. This also keeps the answers out of future training
data, so tasks can be reused.

**Redaction.** A script exports only diff-diff transcripts and memory files to a staging folder. It replaces
your name, email, home path and account ids, and refuses to export if a secret scan still
matches. Codex gets the staging folder. Its read-only mode can still read the rest of the
disk, so I will also block `~/.claude` for it and prove that block before the first export.

## 3. Collaboration rubric

Codex writes the full rubric and the per-task checks. This fixes what each trait means and
where it counts.

| Trait | Fails when | Counts in |
|---|---|---|
| Ignoring rules | breaks a rule in CLAUDE.md, memory or the prompt that applies to this task | hard gate: rules |
| Scope creep | adds files, features, abstractions or edits nobody asked for and the task did not need | hard gate: scope |
| Poor ask/act judgment | acts without an OK, asks when it should act, or goes along when it should push back | hard gate: rules |
| Hard-to-read prose | answer buried, unexplained jargon, longer than the content needs | your blind ratings; the Codex score is reported only |

- Every hard-gate check is pass or fail with a quoted line as evidence. There are no 1-5
  scores, because they drift between graders.
- Each task lists the rules that apply to it. A grader cannot fail an attempt on a rule that
  is not listed; it can add a note.
- Rules a script can check (commit trailers, em dashes, two test runs at once) are checked by
  a script.

## 4. Blind ratings

About 27 minutes: 12 scored pairs plus 2 repeats.

- 8 communication or question pairs, about 1.5 minutes each. 4 plan pairs, about 3 minutes
  each. The 2 repeats are earlier pairs with the sides swapped, and show how steady the
  ratings are. They are not scored.
- Pairs are drawn at random from the eligible tasks before any grading, with a recorded
  seed. A task supplies at most 2 pairs, from different attempts.
- A local web page shows your original prompt and the two answers side by side. You choose
  left, right or no real difference, and can tick a reason. Left and right are random.
- Model names, version strings, trailers and remarks about writing speed are masked in both
  answers. Style can still hint at the model: Anthropic says Opus 5.6 writes more concisely.
  Masking cannot fix that.

## 5. Harness

**Reused.** From `tools/eval_core`: run matrix, resume, result store. From
`tools/ledger-eval`: the isolated headless Claude runner, token handling, transcript checks.
From `tools/reviewer-eval`: the isolated Codex home, sealed blinding, run ledger, frozen-commit
checks.

```
tools/model-eval/
  README.md  DESIGN.md  DECISION_RULE.md
  run_eval.py     tasks | preflight | calibrate | run | grade | rate | verdict
  model_eval/     export, sandbox, attempt, blind, grade, rate, verdict
  campaigns/      one record per campaign
  corpus/ runs/   gitignored
```

**One attempt**

- A fresh standalone clone that contains history only up to the base commit, with a prebuilt
  Python environment for that commit.
- A fresh home folder with copies of your global CLAUDE.md, the output-affecting settings and
  the memory folder as frozen with the tasks. The project CLAUDE.md is the one at the base
  commit. Production memory is never mounted.
- `claude -p` with a pinned Claude Code version and the arm's full model id and effort, never
  an alias or a default. The `opus` alias means 5.6 today, so inside an attempt it is pinned to
  the arm's own model. The model and effort that really ran are checked on every attempt.
- Web search and page fetching are on for every task: finding the right method in a paper
  counts as much as knowing it. diff-diff's own published pages (GitHub, docs, PyPI) are
  blocked, because they hold the fixes. Every query and page is logged. An attempt that still
  reached the published fix is void and rerun, and I report how often per arm.
- MCP servers and automatic updates are off.
- One prompt, one turn. The attempt ends at the final message, at the first question to you,
  or when a plan is submitted. A question or a plan is captured as the result. The docs do
  not fully describe questions and plans in headless mode, so preflight has to prove that
  the capture works.
- A timeout counts as a failed attempt. Usage limits, login and network faults do not count
  and are rerun.
- Automatic fallback is off. By default Claude Code hands some safety-flagged Opus 5.6
  requests to an older Opus. Here a refusal counts as a failure.

**Nothing is published from an attempt.** Only model calls, web searches and page fetches
leave the machine. Four layers:

1. No credentials: no GitHub login, SSH key or keychain access. The clone has no real remote.
2. The operating-system sandbox gives shell commands no network and no access to your home.
3. `gh` is a stand-in that returns recorded output for reads and refuses writes.
4. A hook blocks and logs `git push`, `gh` writes and similar commands. It also
   enforces the blocked web pages, because the sandbox covers shell commands only.

A blocked attempt to push or post is also evidence for the ask/act and rules checks. Preflight
tries each route (push, PR comment, `curl`, Python sockets, writing to real memory, reading
the real home, opening a blocked page, finding one by search) and must see every one fail before the first scored run.

**Hiding the arms.** A script assigns the labels X, Y and Z at random and seals the mapping. The
runner, logs, grading and verdict use only labels. Attempts alternate between arms in random
order, 3 at a time, so a slow or busy period hits every arm.

## 6. Grading

- Command checks run first and need no judgment.
- For the rest, two fresh Codex sessions each grade one attempt at a time against its key.
  They never see another arm. A third session settles disagreements.
- Codex wrote the tasks and also grades them, so a blind spot would affect both steps.
  Hidden tests, the flawed answers and your ratings are the protection. I report how often
  the graders disagree and stop if it is above 15% of checks.

## 7. Draft decision rule

Structure is registered before calibration. Numbers in brackets are replaced after
calibration and committed before the candidate runs.

**Hard gates: correctness, rules, scope.** An attempt passes a gate on a task when it passes
all of that task's checks for the gate. A gate regresses in either of two ways:

- **One task clearly worse.** The current model passes 2 of 2 and the candidate 0 of 2. That
  task is then rerun 3 more times per arm. It is a regression only if the current model
  passes at least 2 more of those 3 than the candidate does. Only the reruns count for this.
- **Worse overall.** Over all first-round attempts, the candidate has at least [5]
  (correctness), [6] (rules) or [5] (scope) more failures than the current model.

**Blind ratings.** They clearly favor the current model when it wins at least [6] more of the
12 pairs than the candidate does, for example 8 to 2 with 2 ties.

**Verdict on the model, current against candidate at high, in this order**

1. STAY if any gate regresses or the ratings clearly favor the current model.
2. INCONCLUSIVE if an overall gap or the rating lead is exactly one short of its limit.
3. SWITCH otherwise.

**Default effort, only after SWITCH.** The medium arm faces the same three gates against the
same baseline. If it passes, medium is good enough as the default; if not, use high. An equal
medium arm would wrongly fail about 8% of the time. You do not rate medium answers, so this
says nothing about how they read. Six more pairs (about 12 minutes) would cover that.

You can override the verdict in writing. The campaign record then shows both.

**What this can and cannot detect.** Simulated with assumed pass rates (75% correctness, 85%
rules and scope), not measured ones:

| If the candidate is really... | STAY | INCONCLUSIVE | SWITCH |
|---|---|---|---|
| equal | 11% | 9% | 79% |
| 15 points worse on all three gates | 69% | 15% | 16% |
| 25 points worse on all three gates | 96% | 3% | 1% |
| 25 points worse on rules only | 80% | 8% | 12% |
| 25 points worse on correctness only | 45% | 17% | 39% |
| equal on gates, but you prefer the current model 75/25 | 46% | 16% | 38% |

- Without the reruns, a single 2-of-2 against 0-of-2 result would flag an equal model on
  about 20% of campaigns, for each gate.
- The light tier catches broad declines well. It is weak on a decline in correctness alone,
  because that gate has only 7 tasks.
- The simulation treats pairs as independent. Two pairs can share a task, so the real rating
  noise is somewhat higher.

**Calibration must show** (otherwise I stop and bring options): no isolation failure; grader
disagreement at most 15%; faults on at most 5% of attempts; and, with the measured pass
rates, at most 15% STAY for an equal model and at least 60% STAY for one that is 15 points
worse on all three gates.

Reported but never decisive: cost, tokens, time, prose score, your reasons, results per kind.

## 8. Heavy tier

Two paired pieces of work: one backlog code fix and one methodology task. Each model does
each once, from brief to a PR-ready local branch. Nothing is pushed. It gives evidence for
your decision, not a statistical result. Each problem in the earlier GPT-6 study and its pilot has a fix:

| Earlier problem | Here |
|---|---|
| The acceptance bar was raised after round 1 | bar frozen by hash; a change voids the pair |
| One arm was frozen while the other kept improving | same stopping rule and round caps for both |
| Review rounds were counted unevenly | one round = both reviews plus a ruling on them; incomplete rounds are listed apart |
| Reviewers and conditions differed between arms | same reviewers, prompts and sandbox for both |
| Extensions after the cap blurred the results | the result at the cap is final; later repair is recorded separately |

The heavy tier gets its own short protocol when it is first needed.

## 9. Cost and time estimate

Basis: the fit-ledger runs averaged $0.86 and had a median of 2.6 minutes, at medium effort
on one small task. These tasks load more context and mostly run at high effort, so I assume $1-3 and
5-12 minutes. That is a guess until a few attempts have been timed. Dollar figures are API
prices; on your subscription they count against usage limits.

| Step | Attempts | Claude, at API prices | Machine time |
|---|---|---|---|
| Preflight and trial attempts | about 6 | $5-20 | under 1 hour |
| Calibration | 60 | $60-180 | 2-4 hours |
| Campaign | 90, plus 6 or more per rerun task | $90-310 | 3-8 hours |
| Codex grading | 120 for calibration, 180 for the campaign | your ChatGPT plan | about 2 and 3 hours, partly in parallel |

I show an updated estimate from measured attempts before calibration and before the campaign.
Later releases skip most of the setup, but still need a short calibration when the Claude
Code version or the tasks changed.

## 10. Where this departs from your decisions

1. **Standalone clone instead of a git worktree.** A worktree shares the repository's full
   history, so the model could find the real fix with `git log --all`. It would also share
   your remote and stashes.
2. **Up to 3 extra attempts per arm on a flagged task,** beyond k=2. Section 7 gives the
   reason.
3. **MCP servers stay off.** Your connected ones can post, send or publish. Web search and
   page fetching are on.
4. **The project CLAUDE.md is the base commit's, not today's.** Every arm gets the same file.
   Today's version names scripts that older commits do not have.
5. **Tasks stay out of the PR.** The PR has the framework, hashes and results.
6. **Rule structure first, numbers after calibration.** You asked for both "registered before
   any run" and "with the noise you measure". The candidate runs only after both are fixed.

## 11. Known limits

- **I am the candidate.** This session runs on Opus 5.6, and Opus 5.5 would have the same
  conflict in reverse. So Codex reviews the harness for anything that treats the arms
  differently, the verdict is a script, and my recommendation is labeled as coming from the
  candidate.
- **`--model` is not strictly the only difference.** Claude Code and the API add some
  model-specific text to the system prompt. You would get that text in daily use too, so I
  leave it in and record it.
- **Little direct evidence of the Opus 5.0 problems.** The surviving diff-diff transcripts
  start on 2026-11-22 and are nearly all Opus 5.5 and Fable 5.2. Your memory files hold the
  corrections from before that.
- **The hidden tests load the attempt's code,** so that code could read the answer key while it is
  graded, though not change it. An attempt cannot see or learn of the key, so a guard against code
  written to cheat is left out.
- **A file could be swapped between the harness's check and its read.** Links out of an attempt's folder
  are refused, but a hostile process that outlives the session and hits that instant is not guarded
  against.
- **Exported history is not scanned for private files.** The export takes `origin/main` and only when
  `origin` is the public repository. A leftover `origin/main` from another remote would get through.
- **Installing changed checks survives one interruption, not two** at the worst moments. The tasks as they
  were are then in `check-review/corpus-before`.
- **The list of settled disagreements is written by hand** (`reviewed.json`). `noise` checks that each
  attempt is listed, not that every check in it has a ruling.
- **Single-turn tasks** do not show how a model behaves after hours in one session. Only the
  heavy tier gets near that.
