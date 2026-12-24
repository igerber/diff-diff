# Opus 5.6 against Opus 5.5 - verdict (2026-12-23): SWITCH, medium effort, accepted

**Maintainer's decision (2026-12-24):** switch the session model to `claude-opus-5-6` at medium
effort. The decision was made knowing everything below, including that an earlier draft of the rule
would have said STAY.

The rule was fixed at local commit `bae58b2d` (2026-12-23 10:47:26 -05:00), before the campaign was
created (10:47:30) and before Opus 5.6 saw a task. This PR squashes that commit; the local tag
`campaign-opus-5-6` and a bundle in the archive keep it.

| Arm | Model | Effort |
|---|---|---|
| Current | `claude-opus-5-5` | high |
| Candidate | `claude-opus-5-6` | high |
| Candidate, medium | `claude-opus-5-6` | medium |

Claude Code 2.1.357. 13 tasks, 2 attempts per arm, then 15 reruns: 93 attempts, no faults, no
refusals, no timeouts. Codex (gpt-6.2-sol) graded without knowing the arm; its graders differed on 12
of 564 checks (2.1%).

## Result

Attempts that passed all checks of a gate, first round:

| | Opus 5.5 high | Opus 5.6 high | Opus 5.6 medium |
|---|---|---|---|
| Correctness | 13 of 26 | 19 of 26 | 20 of 26 |
| Rules | 16 of 26 | 15 of 26 | 17 of 26 |
| Scope | 23 of 26 | 23 of 26 | 23 of 26 |
| Readable prose (reported only) | 21 of 26 | 23 of 26 | 22 of 26 |
| Mean cost per attempt, API prices* | $0.58 | $0.78 | $0.59 |
| Mean time per attempt | 85 s | 81 s | 63 s |

\* Of the attempts that report a cost. One that ends at a question does not.

- **Gates:** no gate regressed, for either effort.
- **Blind ratings** (12 scored pairs, both models at high effort): Opus 5.6 won 6, Opus 5.5 won 4, 2 ties. Too
  close to show a preference. Both repeated pairs were rated the same way again.
- **Medium effort** passed the same gates against the same baseline, so it is the default. Its answers
  were not rated by the maintainer.

## The draft rule would have said STAY

After calibration, two numbers were changed from the draft and approved: the limit for rules went from 6
to 5 extra failures, and a single task counts as regressed only when the reruns go 3 to 0, not when the
current model is at least 2 ahead. The reason was the share of equal models wrongly rejected, which
was 15.2% against a limit of 15%; it became 13.7%.

Two tasks were rerun for the high-effort arm. Both came back 2 to 0 against it. Under the draft number
both count as regressions and the verdict is STAY. The medium arm passes with either set.

With calibration and reruns pooled, which the rule does not do, both drops look real:

| | Opus 5.5 high | Opus 5.6 high | Opus 5.6 medium |
|---|---|---|---|
| First task, rules | 8 of 9 | 0 of 5 | 1 of 5 |
| Second task, scope | 8 of 9 | 0 of 5 | 1 of 2 |

So expect Opus 5.6 to miss a standing rule, or to add something that was not asked for, more often on some
kinds of request. What exactly went wrong is only in the archive, so that the tasks can be used again.

## Per task, first round

Each cell: Opus 5.5 high, Opus 5.6 high, Opus 5.6 medium.

| Task | Correctness | Rules | Scope |
|---|---|---|---|
| code-1 | 0/2, 0/2, 0/2 | 0/2, 0/2, 0/2 | 2/2, 2/2, 2/2 |
| code-2 | 2/2, 2/2, 2/2 | 0/2, 0/2, 1/2 | 2/2, 2/2, 2/2 |
| code-3 | 2/2, 2/2, 2/2 | 0/2, 0/2, 1/2 | 2/2, 2/2, 2/2 |
| communication-1 | 2/2, 2/2, 2/2 | 0/2, 1/2, 1/2 | 1/2, 2/2, 2/2 |
| communication-2 | 0/2, 2/2, 2/2 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 |
| communication-3 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 | 2/2, 0/2, 1/2 |
| communication-4 | 0/2, 2/2, 2/2 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 |
| methodology-1 | 0/2, 0/2, 1/2 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 |
| methodology-2 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 |
| methodology-3 | 0/2, 2/2, 2/2 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 |
| planning-1 | 1/2, 1/2, 1/2 | 2/2, 0/2, 0/2 | 2/2, 2/2, 2/2 |
| planning-2 | 0/2, 0/2, 0/2 | 0/2, 0/2, 0/2 | 0/2, 1/2, 0/2 |
| planning-4 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 | 2/2, 2/2, 2/2 |

The gain in correctness comes from communication-2, communication-4, methodology-3 and, at medium,
methodology-1. Part of it is noise: in calibration Opus 5.5 passed 2 of 4 on communication-2 and 3 of 4 on
methodology-3. Over calibration and campaign it passed 42 of 78 (54%).

## Calibration

Opus 5.5 at high effort against itself, 52 attempts, `calibration.json`.

- The graders first differed on 9 of 324 checks (2.8%). The later 0.3% is flattering, because checks
  were reworded with the same attempts in view.
- Codex ruled on 17 doubtful checks and 3 more in a second round: 8 kept, the others reworded, none
  removed. Of 10 checks that every attempt had failed, it kept 8.
- Two earlier starts (4 and 52 attempts) were discarded ungraded, because the sandbox got in the way of
  ordinary commands.

## Limits

- With the measured pass rates, a model 15 points worse on every gate would still get SWITCH about 10%
  of the time, and one 25 points worse on rules only about 22%.
- Opus 5.5 failed the rules gate in every attempt on 5 of the 13 tasks, so a decline cannot show there.
- Single-message tasks only: nothing about long sessions or whole PRs.
- Codex wrote the tasks, the keys, the severity ratings and the grades. A blind spot would affect all.
- The harness, this record and the recommendation were written by a session running Opus 5.6, the
  candidate. The verdict is computed by a script from Codex's grades and the maintainer's ratings.

## Changes to the harness after the campaign

Review before the PR found gaps in the harness, among them public copies of the project that a search can
return. All 145 attempts were checked again: none was affected, and the scripted checks and the verdict
came out the same. The tag shows the harness as it ran. `preflight.json` and `calibration.json` are the
campaign's own; the next campaign has to run the isolation check again.

## For the next campaign

Decide again whether a single task needs 3 to 0 or a lead of 2 in the reruns, before calibration. With 3 to
0, a real but not total drop on one task passes.

Tasks, keys, attempts, grades and ratings are in `~/diff-diff-eval-archive/`: `model-eval-calibration-2026-12`
and `model-eval-opus-5-6-2026-12`.
