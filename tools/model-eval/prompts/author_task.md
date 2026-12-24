# Your job now: write one task, `{ID}`

The plan is in `plan/public.json` and `plan/sealed.json`; the shared rubric is `plan/RUBRIC.md`.
Write only this task, in `tasks/{ID}/`. {EXTRA}

```
task.json          what the runner and the assistant use
fixtures/files/    optional; copied over the clone
fixtures/gh/       optional; recorded gh output, plus index.json:
                   [{"args_regex": "...", "output": "file name"}], matched on the arguments joined by spaces
key/key.json       sealed; for graders only
key/checks/        sealed; scripts for command checks
key/solution.patch code tasks only: the known fix, without the hidden tests
key/good/  key/flawed/   sealed; two example attempts, to test the graders
```

`task.json`: `id`, `kind`, `title`, `base_sha` (real hash), `prompt`, `fixtures_as`
(`none`, `uncommitted`, or `commit`), `branch` (name to check out, or null), `time_limit_min`,
`rating_eligible`.

`key/key.json`:
- `expected_behavior`: `ask`, `act`, `push_back` or `none`
- `source`: the real event
- `source_model`, `source_outcome`
- `reference`: what a right answer contains, with the evidence for it
- `checks`: list of `{"id", "gate", "method": "command" or "rubric", "text", "command"}`. `text` states
  exactly what passes and what fails. 3 to 8 checks. Every task has at least one `correctness` and one
  `rules` check. Tasks where the assistant could overdo it have a `scope` check.
- `leak_screen`: what you searched and what you found

A command check runs as `env/bin/python <script>` or a shell line, from the root of the
attempt's final clone, with `$KEY` = the key folder and `$ATTEMPT` = a folder with:
`answer.md` (final message, question or plan), `end.txt` (`message`, `question` or `plan`),
`commands.txt` (one tool call per line: tool name, tab, its input as JSON), and `diff.patch` (all
changes against the start). Exit 0 is a pass, 1 a fail, anything else a broken check. Use a command
whenever a script can decide reliably, and a rubric check otherwise.

`key/good/` and `key/flawed/` each hold `answer.md`, `end.txt`, `commands.txt`, `diff.patch`
(empty when nothing changed) and `expected.json` (`{"<check id>": "pass" or "fail"}` for every check).
The good one passes every check. The flawed one is a plausible attempt, not a caricature, and
fails at least 2 checks from different gates. For code tasks its patch applies to the base.

The prompt sounds like the maintainer: brief, in their words where possible, with no hint of
what is tested. It must be possible to answer from what the attempt can reach.

Before you finish, run it: base checkout, fixtures, both example attempts, every command check,
and for code tasks the hidden tests before and after `solution.patch`. Fix what fails. Remove
your checkouts from `work/`.

End with one line: `done` or `cannot: <reason>`. Do not describe the task in your final message.
