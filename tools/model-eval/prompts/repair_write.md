# Your job now: repair task `{ID}`

It exists in `tasks/{ID}/`; its plan entry is in `plan/sealed.json`, the rubric in `plan/RUBRIC.md`, the
format in `format.md`. The reviewer's complete list is `repair/{ID}.0.json`.

Fix every `blocking` problem with the smallest change that settles it, and leave everything else
alone; fix a `minor` one only if it is a line or two. Prefer removing an unreliable check over adding
rules and exceptions to it, but keep at least one `correctness` and one `rules` check and 3 checks in all.
Look for the same fault in the task's other checks. If a problem is mistaken, do not change the task
for it: say why, with evidence, in `repair/{ID}.answers.md`. In that file also say in a line how each
other problem was settled. Keep `id`, `kind`, `title` and `base_sha`.
The plan is read-only, and the task folder is what counts. If the task cannot be made to work, do not
retire or disable it: end with `cannot: <reason>`.

Before you finish, try each changed check on the attempt the reviewer described, on both example
attempts, and on one different correct attempt. Keep the example attempts and `expected.json` in
step with the checks. Remove your checkouts from `work/`.
End with one line: `done` or `cannot: <reason>`. Do not describe the task in your final message.
