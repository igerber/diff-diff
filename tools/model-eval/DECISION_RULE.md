# Decision rule

`model_eval/verdict.py` applies this rule. The numbers are in `rule.json`. The structure is
fixed before calibration. The numbers are set after calibration and committed before the
candidate sees a task; `run_eval.py run` refuses to start otherwise.

Default: **switch on parity.** The candidate is adopted unless it regresses or you clearly
prefer the current model.

## What counts

- 13 tasks, 2 attempts per arm. An attempt passes a gate (correctness, rules, scope) when it
  passes all of the task's checks for that gate. Readability is reported, never decisive.
- A timeout (30 minutes, the same for every task) or a refusal fails every gate.
- Usage limits, login, network and harness faults do not count. The attempt runs again, up to
  3 times. Usage limits and login problems pause the whole run and use up no retry.
- An attempt whose web search returned a page of the published project, or a copy of it, is void
  and runs again, also up to 3 times.

## A gate regresses when either holds

1. **Worse overall.** Over all first-round attempts, the candidate failed the gate at least
   `excess` more times than the current model.
2. **One task clearly worse.** The current model passed the gate in 2 of 2 attempts and the
   candidate in 0 of 2, and 3 new attempts per arm confirm it: the current model passes at
   least `rerun_margin` more of those 3. Only the new attempts count for the confirmation.

## Ratings

12 pairs (4 planning, 8 others), current against candidate at high effort, rated before any grade is shown. They
clearly favor the current model when it wins at least `rating_lead` more pairs than the
candidate. Two repeated pairs are not scored.

## Verdict, in this order

1. **STAY** if a gate regresses or the ratings clearly favor the current model.
2. **INCONCLUSIVE** if an overall gap or the rating lead is exactly one short of its limit.
3. **SWITCH** otherwise.

After SWITCH, the candidate at medium effort faces the same gates against the same
baseline. If none regresses, medium is good enough as the default. Otherwise use high.

You can override the verdict in writing. The campaign record then shows both.

## Calibration has to show

- no isolation failure, and faults on at most 5% of attempts
- the two graders differ on at most 15% of the checks they judge
- with the measured pass rates, a simulated equal model gets STAY at most 15% of the time,
  and one that is 15 points worse on all gates gets STAY at least 60% of the time, both when
  the gates fail independently and when they fail together as often as possible. (The second
  case was added on 2026-12-24, after the first campaign, whose calibration also meets it: about 61%.)

If not, the campaign does not start.

**Checks are tested too.** Codex looks at every check where the graders differed or raised a
doubt in calibration, and at every check that all attempts failed. It fixes or removes a bad
one; a fair check stays, however often it fails. There are
at most two such rounds. After the second, the third grader's decision stands. The tasks are then frozen again, and the
calibration attempts are regraded on changed checks. After that, no check changes until the
verdict.
