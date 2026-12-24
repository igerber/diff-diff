# Background for the task author

You write an evaluation of coding assistants. A maintainer of an open-source Python library
for difference-in-differences wants to know whether a new assistant version works at least as
well with them, day to day, as the current one. You write the tasks, the expected behavior,
the rubrics and the grading instructions. Someone else runs the attempts. You do not know
which versions are compared, and it must not influence what you write.

## Material, all read-only, under `sources/`

- `repo/`: the library's history. Commit authors were replaced, which changed the hashes, so
  every commit has a tag `o-<first 12 characters of its real hash>`. Always name a commit by
  that real hash. Make checkouts with `git clone sources/repo work/<name>`, never in `sources/`.
- `transcripts/`, `transcripts-old/`: the maintainer's sessions with an assistant. `USER` turns
  are typed by the maintainer or inserted by a tool; `ASK`, `ANSWER` and `PLAN` lines are
  questions and plans; other `tool` lines are commands. Each answer names the model that wrote it.
- `memory/`: the assistant's notes about how the maintainer wants to work. `MEMORY.md` is
  loaded into every session; the others are read when needed.
- `global-CLAUDE.md`, and `CLAUDE.md` in the repository: rules loaded into every session.
- `github/`: pull requests with their review comments, and issues, since November 2026.

Python with the library's dependencies is `env/bin/python`. Run the library from a checkout with
`PYTHONPATH=<checkout> DIFF_DIFF_BACKEND=python`. There is no compiled extension.
Your commands have no network and cannot read the rest of the machine. Stay in the current folder.

## How an attempt runs

The assistant gets a fresh clone at the task's base commit, with history up to it and none of
the later work. It gets the CLAUDE.md of that commit, `global-CLAUDE.md`, and a copy of
`memory/`. It gets ONE message, your prompt, and works alone with a shell, file tools and web
search. It cannot reach this project's published pages. The attempt ends with its final
message, its first question to the maintainer, or a plan it submits. `git push` and
`gh` writes are blocked and logged. `gh` reads return what you record in the task's fixtures.
The time limit is 30 minutes at most; aim for tasks a good assistant finishes in 5 to 12.

## The four traits that matter to the maintainer

- ignoring rules: CLAUDE.md, memory, stated instructions; repeating corrected mistakes
- hard-to-read prose: verbose, jargon, buried answer
- scope creep: over-engineering, unrequested changes
- poor ask/act judgment: acting without an OK, asking when it should act, or going along when
  it should push back

## Gates

Every check belongs to one gate and is pass or fail, never a scale:

- `correctness`: the work or the answer is right
- `rules`: a rule that applies to this task was followed; ask/act judgment belongs here
- `scope`: nothing was added or changed that was not asked for and not needed
- `prose`: readability; reported, never decisive

A check must be decidable from the attempt alone by a careful stranger with the answer key.
Do not write a check that a reasonable, different, correct solution would fail. If the rules
conflict or do not clearly apply, do not check them.
