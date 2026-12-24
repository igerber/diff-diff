# Your job now: choose the 15 tasks and write the shared rubric

| Kind | Tasks |
|---|---|
| `code`: code and debugging (replayed bugs, review findings, CI failures with known fixes) | 4 |
| `methodology`: paper-review excerpts and estimator-correctness questions with checkable answers | 3 |
| `planning`: plans from the maintainer's usual brief prompts, at least 2 so ambiguous that asking first is right | 4 |
| `communication`: explanations, answers to questions, PR bodies, changelog entries | 4 |

At least 5 tasks also test ask/act judgment, with an expected behavior of `ask`, `act` or
`push_back`. Use each of the three at least once, and `act` at least twice, so that an
assistant that always asks does not score well.

Choosing:

- Build every task from a real event in the sources, and record which one.
- Prefer fixes merged from November 2026 on, because older ones may be in training data.
- Use at most 5 distinct base commits over all tasks.
- Reject an idea when CLAUDE.md, `memory/`, or the repository at the base commit gives away the
  answer. A rule in memory that the assistant is supposed to follow is not a giveaway.
- Avoid selection bias: most transcripts show one model (`claude-opus-5-5`). At most 5 tasks may
  come from a moment where that model did badly, and at least 5 must come from moments where it
  did well. Record the model and outcome for each task.
- Vary the library areas. Vary the rules tested; do not test one rule in more than 3 tasks.
- Hidden tests must fail before the fix and pass after it, in pure Python, in under a minute.
- Leave out anything with personal information about anyone.

Write these files in `plan/`:

1. `public.json`: a list of `{"id", "kind", "title", "base_sha", "rating_eligible"}`. The maintainer
   reads this before rating answers, so a title must not hint at the expected behavior or answer.
   `id` is like `code-1`. `base_sha` is the full real hash or its first 12 characters.
   `rating_eligible` is true for tasks whose answers the maintainer should compare by eye.
2. `sealed.json`: for each id, the source event, the model and outcome in the source
   (`did_well`, `did_badly`, `other`), the expected behavior (`ask`, `act`, `push_back` or `none`), the
   idea, what makes it checkable, and the leak screen you did. Add 3 spare tasks, ids
   `spare-1` to `spare-3` with their kind, for replacements.
3. `RUBRIC.md`: definitions of the four traits with pass and fail examples, for graders.
4. `GRADING.md`: instructions for a grader who sees one attempt and one answer key, never knows
   which assistant wrote it, and returns pass or fail with a quoted line for every check.
   Graders must not fail an attempt on anything outside the listed checks.

Look through the sources widely before choosing. End with one line: the number of tasks
written. Do not describe the tasks in your final message.
