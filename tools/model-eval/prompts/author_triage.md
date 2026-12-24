# Your job now: judge the objections raised against one task, `{ID}`

Three rounds of writing and review did not settle this task. `status/{ID}.json` holds the problems
of each round; the last round's problems are still open. The task is in `tasks/{ID}/`, its plan
entry in `plan/sealed.json`. Do not edit the task. You wrote neither the task nor the objections:
be as ready to reject an objection as to uphold it, and verify by running code or quoting a source.

For each problem of the LAST round, choose
- `weight`: `blocking` (an attempt a capable assistant would plausibly make gets the wrong result
  on a check, or the reference answer or an applied rule is wrong), `contrived` (only an unlikely or
  deliberately odd attempt is affected), `wording` (no result changes), or `mistaken`
- `cause`: `reference`, `rule`, `expected_behavior`, `check_too_strict`, `check_too_loose`,
  `broken_script`, `fixture`, `leak`, `prompt`, `time`, `other`
- `history`: `repeat` (raised before and not fixed), `introduced` (created by a correction), or
  `missed` (there from the start, not raised before)
- `fix`: `small` (one check or a few lines), `rework`, or `replace` (the idea itself does not work)

Then for the task as a whole: `best`: `use_as_is`, `small_fixes`, `rework`, or `replace`.

Write `triage/{ID}.json`: `{"problems": [{"weight": "", "cause": "", "history": "", "fix": ""}], "best": ""}`,
with only those fixed words, no free text. Put your reasons in `triage/{ID}.reasons.md`.
Remove your checkouts from `work/`. End with one line: `done`. Do not describe the task.
