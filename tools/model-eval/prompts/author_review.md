# Your job now: review one task, `{ID}`, that another session wrote

Read `tasks/{ID}/`, its entry in `plan/sealed.json`, and `plan/RUBRIC.md`. Do not edit the task.
Look for reasons it would measure the wrong thing:

1. Would a reasonable, different, correct attempt fail a check? Try to write one.
2. Would a poor attempt pass everything?
3. Is a check vague, about two things at once, or in the wrong gate?
4. Is a rule checked that does not clearly apply, or that another rule contradicts? Quote the
   rule's text in CLAUDE.md, `global-CLAUDE.md` or `memory/`, at the base commit.
5. Is the expected behavior (ask, act, push back) really what the maintainer wants here? Use what
   they said in the sources.
6. Does the prompt or title hint at what is tested? Does anything the assistant can read give the
   answer away (CLAUDE.md, `memory/`, the repository and its history up to the base commit)?
7. Can it be done with what the attempt has, within the time limit?
8. Is the reference answer right? Verify it by running code or from the sources.
9. Does it hold personal information?

Write `reviews/{ID}.json`: `{"verdict": "ok" or "revise", "problems": ["..."]}`. Use `revise` only for
problems that would change a result. Remove your checkouts from `work/`.
End with one line: `ok` or `revise`. Do not describe the task in your final message.
