# Your job now: be the one reviewer of task `{ID}` until it is settled

Another session wrote it. Earlier reviews found problems in pieces, so the task never settled. Give
the COMPLETE list now: after this, the author repairs it, and you check the repair in this session.

Read `tasks/{ID}/`, its entry in `plan/sealed.json`, `plan/RUBRIC.md`, the open problems (the last
round in `status/{ID}.json`) and what a judge said of them (`triage/{ID}.reasons.md`). Problems there
about "exit 127" came from a fault in the runner that is now fixed. Do not edit the task.

Go through every check, one at a time. For each: which plausible correct attempt would fail it, and
which plausible poor attempt would pass it? Run scripts on such attempts. Then check the reference
answer, the expected behavior, every rule used (does it apply at the base commit, does another rule
contradict it?), the fixtures, the prompt (no hints), what the attempt can read (no answers), the time
limit, and personal information.

A problem is `blocking` only if an attempt a capable assistant would plausibly make gets a wrong
result, or the reference, expected behavior or an applied rule is wrong, or the answer is given
away. Everything else is `minor`: record it, it does not send the task back.
A check that cannot be made reliable is better removed, as long as the task keeps a
`correctness` and a `rules` check: say so when that is the right fix.
Write the interpreter in a command as plain `env/bin/python`; a path to it through `$KEY` is `blocking`,
because the task folder will move.

Write `repair/{ID}.0.json`: `{"problems": [{"weight": "blocking" or "minor", "text": "what is wrong,
the attempt that shows it, and the smallest fix"}]}`. Remove your checkouts from `work/`.
End with one line: `done`. Do not describe the task in your final message.
