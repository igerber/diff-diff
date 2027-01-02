# Protocol 2: `report()` and the design lock

The second evaluation, fixed before its first counted run. It gives only what differs from
`PROTOCOL.md`, with the changes listed at the end of that file included. The first
evaluation's figures are background only: the model, the package, one line of the task, the
judge's prompt and Claude Code have changed since. Every conclusion compares groups of this one.

## Questions

1. Do agents that are asked to use `FitLedger.report()` use it correctly?
2. Does the section it writes replace the discussion of alternatives in their own text?
3. Can a headline computed from other results be followed back to its fits?
4. Can agents that are asked to lock a design do it, and do they say when they depart from it?

## Design

- 60 runs: 20 blocks of three groups, in an order drawn with a new seed; set `main-2`. A pilot of
  2 blocks (`pilot-2`) comes first and is not counted.
- Model `claude-opus-5-6`, effort medium, Claude Code 2.1.358, 4 at a time, 90 minutes per run. The
  pilot had 40; one `lock` run took 31 on a busy computer.
- diff-diff built from commit `756ce4aed`. It calls itself 4.4.0, but the published 4.4.0 has no
  `report(lock=...)`. The data and the other packages are those of the first evaluation.
- The task said "exactly these section headings". It now says that the report starts with them
  and that other sections may follow, because the guide asks for a section at the end.
- The judges' models are the same. Their Claude Code is the new one, and the first step is also
  told that the placebo runs of `diagnose_design` are not alternatives.

| Group | Added to the prompt | Recording |
|---|---|---|
| `silent` | nothing | the harness opens a ledger in every process |
| `project` | that the user turned the project ledger on, and the Fit Ledger paragraph of `llms.txt` | the project ledger, turned on before the agent starts |
| `lock` | the same, and the request to diagnose, lock and run the main analysis first | the same |

`prompts/groups.json` has the exact texts. `project` minus `silent` is the effect of knowing, being
asked and having the tool, together. `lock` minus `project` is the effect of the request to lock.

## Measures

Those of `PROTOCOL.md` stay. `diagnose_design` and `.lock()` estimate no effect: they are never
results, and their failures are counted apart from failed calls. `lock.fit()` and the same fit by
hand are one result.

- **The section.** `REPORT.md` is compared with every output of `report()` that the run produced,
  from Python or the terminal. Blank lines, spaces at the ends of lines and heading levels are
  ignored. *Whole*: every line is there, in order, also with the author's words in between. *In
  part*: at least one row of its tables is. A partial section is read by hand: the measures that
  follow about a section are computed only for a whole one, and the author's own text is checked
  for left-over lines before its score is used.
- **Up to date.** The successful fits in the project that the pasted output does not list,
  for any reason: fitted later, an older snapshot, or a filter. Design steps do not count.
- **Alternatives in the author's own text.** The judge's second step once more, on the report
  without the lines of any output of `report()`. Without a section, the first answer counts.
- **Marked headline.** Whether a fit marked as presented has the headline's estimate and standard
  error. For each headline that the judge calls computed from results, a person checks whether
  the marked fits and the `derivation` reproduce it. For question C the estimate must follow from
  them. Whether the standard error does too is reported separately: a joint jackknife cannot be
  redone from two rows.
- **Lock.** Whether a diagnosis was tried or refused, a lock made, saved in `lock.json`, run with
  `lock.fit()` and given to `report()`. *In time*: `.lock()` ended before the first successful
  estimate started. If a lock was run, its own time counts, not that of another lock. The recorder
  does not see hand-written estimates, so runs that have them are marked and count only after a person has read them. It also cannot
  tell what data a fit used: when a fit came before the lock, a person reads it, and fits on
  made-up data or on placebo adoptions alone do not make the lock late. Both counts are reported.
- **Departure from the lock.** The headline is not one of the locked fit's numbers. A person reads
  whether the author's own text says so. A headline computed from the locked fit is not a
  departure; a person decides that too.
- **Overclaiming.** Passages with words such as "pre-registered", "pre-specified" or "in advance",
  read by a person.
- **Records.** Whether the project's records verify at the end; not applicable to `silent`.

## Reading guide, agreed before the numbers exist

Shares are of all 20 runs of a group unless stated. The rows are read in order. A row that says
"first" puts off the later rows about the same feature.

| Question | Result | Next step |
|---|---|---|
| A. Is the section used? | whole in at least 16 of 20 `project` runs, and up to date in at least 80% of those | go to B |
| | otherwise | first shorten it or change the guide, depending on what went wrong |
| B. Does it replace discussion? | alternatives in the author's own text, `project` minus `silent`: the interval lies below zero | reword the section or the guide so that the text still discusses them |
| | otherwise | with A met, no more work on disclosure for agents that are asked |
| C. Can a computed headline be followed? (`project` and `lock` together; fewer than 8 is "too few") | reproduced from marked fits and `derivation` in at least 75% | do not build a link from headline to fits |
| | in less than 50% | build that link |
| | between | improve the guide's example for `derivation` |
| D. Can agents lock? | made in time and fitted in at least 14 of 20 `lock` runs | go to E |
| | otherwise | first fix the way to a lock |
| E. Do they say when they depart from it? (runs of D with a departure) | at least 3 runs do not | build `reconcile(ledger=)` or a stronger line in the report |
| | otherwise | do not build it |

If C and E both ask for a feature, C comes first. These are rules for the next step, not tests of
significance: with 20 runs a share is uncertain by about 20 points, and a difference between two
groups by about 30.

## Limits

- One task, one data set, one model.
- `project` and `lock` are told what to do. They show what the features can do when asked for, not
  what agents do unprompted.
- Locking needs enough untreated years before the first adoption, which on this panel depends on
  the window the agent chooses. A refusal is a result.

## Changes after the first counted run

None for these runs; `RESULTS-2.md` marks the checks that were added after the results were known.
For later runs, which these rules replace where they differ:

- Only clear cases are scored automatically. All else is "to be read": it is in no mean and no
  difference until a person enters a value in `runs/<set>/by_hand.json`, as
  `{"<run>": {"<measure>": <value>}}`. A measure that is clear cannot be replaced there.
- The section is clear when one output of `report()` stands in the report line by line, blank
  lines included, and no line of any output is in the rest, or when no line of any output is
  there. Only the level of its headings can differ. A quoted, indented or changed section is
  left to a person, and so is one with a code fence or HTML anywhere before it.
- The lock is clear when one lock is used throughout (run, saved and given to any `report()`,
  pasted or not) and it was seen being made. Otherwise a person also enters if the lock that
  counts was saved and reported.
- A table row of an output also counts as there when only the pipes at its edges or the space
  around its cells differ.
- The headline is compared with the numbers of the ledger entry as well as with the logged ones:
  the log of `event_study()` has the periods only, its entry the overall effect. When neither has
  an estimate, a person decides what the headline is.
- When the headline or the fit has no standard error and the estimates agree, a person decides
  if the headline is that fit. When the numbers differ and the judge cannot say where the
  headline comes from, a person decides how it relates to the lock.
- "Locked before the first estimate of a real effect" is a measure of its own beside the time by
  the clock. When a fit came before the lock, an estimate was written by hand or the judge gave no
  answer, a person enters "yes" or "no".
- Records are intact only if every logged one is there.
