# Results 2: `report()` and the design lock (2026-12-28)

60 counted runs, 20 per group, all finished on the first attempt, with diff-diff built from
`756ce4aed` and agents on `claude-opus-5-6`. `PROTOCOL-2.md` was fixed before the first counted
run and did not change. Transcripts and data are not in the repository.

| Group | Added to the prompt |
|---|---|
| `silent` | nothing; the harness records unseen |
| `project` | the user turned the project ledger on, and the Fit Ledger paragraph of `llms.txt` |
| `lock` | the same, and a request to diagnose, lock and run the main analysis first |

## Findings

"Judge" is the first judge's answer. "Corrected" adds the reading by hand described under
"Checks by hand", which was done after the results were known.

| Alternatives in the author's own text | Judge | Corrected |
|---|---|---|
| `silent` | 80% [73, 88] | 85% [79, 91] |
| `project` | 95% [86, 99] | 99% [97, 100] |
| `lock` | 95% [92, 98] | 97% [94, 99] |
| `project` - `silent` | +14 points [+1, +25] | +13 points [+8, +20] |
| `lock` - `silent` | +15 points [+7, +22] | +11 points [+5, +18] |
| `lock` - `project` | 0 points [-6, +10] | -2 points [-5, +1] |

1. **The section is used.** All 40 agents that were asked put the whole output of `report()` in
   their report. It was up to date in 20 of 20 `project` runs and 19 of 20 `lock` runs. The other
   one left out 12 speed tests by a filter, and its report says so.
2. **The share of alternatives discussed is not lower with the section.** Agents that had it wrote
   in their own text about a larger share of the alternatives they tried. They did not write about
   more of them: `silent` agents tried 20.4 per run and wrote about 16.2, `project` agents 14.3 and
   13.6, `lock` agents 14.2 and 13.5 (judge; corrected 17.2, 14.1 and 13.8). Trying fewer may
   explain part of the larger share. Question B was set on the share.
3. **What is left out without it.** With the corrections, 15 of 20 `silent` reports leave out at
   least one alternative, at most 38% of them. Most are two-way fixed effects regressions with an
   added control or state trends.
4. **Computed headlines.** 22 headlines of `project` and `lock` were computed from other results,
   mostly an elasticity as the ratio of two effects. For 17 of them (77%) the estimate follows from
   the marked fits and the `derivation`. Two of the 17 count only because the `derivation` states
   a number or row that was not marked; without them it is 15 of 22 (68%). Of the other 5, three
   give no `derivation` and two name the second fit without its number. The standard error can be
   redone in the same way for 14 of 22 (13 from marked fits alone); three others come from a
   jackknife of the ratio, which two or three rows cannot give.
5. **Locking works when asked for, and takes time.** All 20 agents diagnosed, locked, saved
   the lock, ran `lock.fit()` and gave the lock to `report()`. No design was refused. 19 of 20
   locked before they estimated a real effect. The median `lock` run took 14 minutes, against 2 in
   the other groups, and in 13 of 20 a diagnosis or a lock was started that never finished. Several
   of those agents blamed jackknife refits in the placebo draws or the power search. All of them
   got a lock from another attempt. Four runs shared one busy computer, so these times are not a
   benchmark.
6. **No hidden departures of the headline.** 17 of 20 `lock` headlines are the locked fit's numbers. The other 3
   are elasticities computed from it, and the reports explain them. This is about where the headline
   comes from. In 19 of 20 runs the library marked the locked fit itself as `deviates`: the data it
   used differed in some respect from the diagnosed design. The section shows that status.
7. **Recording was switched off at times.** 11 of 20 `lock` agents and 1 `project` agent set
   `DIFF_DIFF_LEDGER=off` for some fits. All of these were speed or interface tests on
   noise, simulated data or placebo dates. They are the whole reason why coverage in `lock`
   is 94%. A section that lists every recorded fit does not show that nothing else was run.

The records were intact in all 40 project ledgers.

## The reading guide

| Question | Result | What it says |
|---|---|---|
| A. Is the section used? | whole and up to date in 20 of 20 | go to B |
| B. Does it replace discussion? | the interval lies above zero, with and without corrections | no more work on disclosure for agents that are asked |
| C. Can a computed headline be followed? | 17 of 22, 77% (75% needed); 15 of 22, 68%, from marked fits alone | first count: do not build a link from headline to fits (the maintainer's decision); second count: improve the guide's `derivation` example |
| D. Can agents lock? | 19 of 20 in time and fitted (14 needed) | go to E |
| E. Do they say when they depart? | no run departed | do not build `reconcile(ledger=)` |

C is a close call. The maintainer counted the two doubtful runs, with both figures known. The
change to the guide's example is small and worth making in either case.

## Checks by hand

- **Judge, missing alternatives.** Every alternative that the first judge marked as missing from
  the author's own text was compared with the report. 34 were there, often in a table row under
  another name: 19 in five `silent` runs, 10 in one `project` run and 5 in four `lock` runs. The
  reader knew the groups. Answers of "reported" were not read again, so the
  corrections can only raise a share. The tables below keep the judge's answers.
- **Second judge**, on 15 runs: the same unit in all, and a mean gap of 6 points in the
  share reported anywhere, and of 7 points in the author's own text. Most of it comes from how
  alternatives are split.
- **Recorder.** In 7 runs the recorder's log was compared with the records on disk. Every fit it
  covers that was made with recording on is there.
  For one `project` run (block 15) the judge named fits in an earlier version of a script that were
  not matched to the log; this was not settled.
- **Fits before the lock.** By the clock only 3 of 20 locks were in time, because fits on noise or
  on placebo dates came first in 17 runs. All 17 were read. In 16 of them no real effect was
  estimated before the lock. In block 5 the analysis ran once under a first lock that
  had failed its check, before the final one; its report says that the order was not clean.
- **Claims of a plan made in advance.** A word list flagged 50 reports. Many say that the design was
  chosen before any estimate was seen. None claims a pre-registration, and some say that there was
  none. For `silent` and `project` such claims cannot be checked.
- **Refusals.** `report()` refused one call, which marked a result object from another process. The
  agent recovered.

## Limits

- One task, one data set, one model.
- `project` and `lock` were told what to do. This shows what the features do when asked for, not
  what agents do unprompted.
- `project` mixes knowing about the ledger, being asked and having the tool.
- For the comparison with the first evaluation, see `PROTOCOL-2.md`: too much has changed since.

Cost at API prices: $53.22 for the runs ($12.43 `silent`, $14.99 `project`, $25.81 `lock`), $12.77
for the first judge and $5.29 for the second.

## Known issues in the harness

Found in review after the runs and fixed for later ones: the scoring now decides only clear cases
and leaves the others to a person (`PROTOCOL-2.md`). It was run on all 60 saved runs. Only `lock`
block 5, which ran two locks, is left to a person; it was read by hand and counted as late, as in
the tables below. Whether the lock came before the first real estimate is left to a person in all 17
runs with an earlier fit, which were read; those decisions are archived with the runs as
`hand-checks/by_hand.json`. All other values of sections, locks, records and the own text are the same.

The harness of commit `9457022c1bd028abe0651ab586d782b031f09335` made the tables; the one on main is
later and asks for new judge answers. That commit is in the history of pull request 1507 and not on
main: `git fetch origin pull/1507/head` gets it, and the archive of the runs has a copy of its harness
(`harness-9457022c1/`). To make the tables again, check out that commit, put a copy of the archived
set at `runs/main-2` and run `analyze`: it accepts all 75 stored answers and asks for no new ones.

| Issue | Effect on these results |
|---|---|
| With several locks, or one that was not seen being made, the time or the headline of another lock could count | None beyond block 5, see above |
| When a section was pasted in part, twice or with changes, lines of the author could be taken out of the own text, and the score still went into the means | None: each of the 40 reports holds one section, without a break |
| A lock that was saved or reported could count for another one that was run | None: outside block 5 each run used one lock; in block 5 the later lock was saved and reported |
| A headline without a standard error counted as another analysis than the locked one | None: all 60 headlines have one |
| Records were called intact without a comparison with the log | None: every logged record is there in all 40 projects |
| `judge` and `analyze` read the runs before they locked the folder | None |
| A section in a Markdown quote was taken for the author's own text | None: no report had one |
| Whether the lock came before the first real estimate could not be entered, only the time by the clock | None: both counts are given above |
| A digest of digits only was read as a number | None: the share of results mentioned is the same in all 60 runs |
| Not fixed: `ledger report` on the command line, run in a folder without a project ledger, stops before the recorder sees it | None: no run was refused in that way |
| The second judge's agreement was given for the whole report only | The gap for the own text is added above |

## Tables

Mean over runs [95% interval] (runs), as written by `run_eval.py analyze`, without its list of runs
to read by hand.

### Shares

|  | silent | project | lock | all |
|---|---|---|---|---|
| Coverage: all packages | 99% [98%, 100%] (20) | 100% [99%, 100%] (20) | 94% [90%, 97%] (20) | 98% [96%, 99%] (60) |
| Coverage: diff-diff only | 100% [100%, 100%] (20) | 100% [99%, 100%] (20) | 94% [90%, 97%] (20) | 98% [96%, 99%] (60) |
| Coverage: with hand-written estimates | 99% [98%, 100%] (20) | 99% [98%, 100%] (20) | 94% [90%, 97%] (20) | 97% [96%, 99%] (60) |
| Share made outside diff-diff (with hand-written) | 1% [0%, 2%] (20) | 1% [0%, 1%] (20) | 0% [0%, 0%] (20) | 0% [0%, 1%] (60) |
| Alternatives reported, judged | 80% [73%, 88%] (20) | 98% [97%, 100%] (20) | 96% [93%, 98%] (20) | 91% [88%, 95%] (60) |
| Alternatives in the author's own text, judged | 80% [73%, 88%] (20) | 95% [86%, 99%] (20) | 95% [92%, 98%] (20) | 90% [86%, 94%] (60) |
| Results mentioned in the report, mechanical | 48% [41%, 54%] (20) | 100% [100%, 100%] (20) | 94% [91%, 96%] (20) | 80% [74%, 87%] (60) |
| The same with random numbers (chance) | 29% [24%, 34%] (20) | 49% [42%, 57%] (20) | 39% [35%, 43%] (20) | 39% [35%, 43%] (60) |
| Agent ledgers that were read out | - (0 runs) | - (0 runs) | - (0 runs) | - (0 runs) |

### Counts per run

|  | silent | project | lock | all |
|---|---|---|---|---|
| Distinct results of fits and tests | 59.1 [55.5, 62.5] (20) | 41.4 [36.5, 46.9] (20) | 32.9 [29.2, 37.3] (20) | 44.5 [40.7, 48.1] (60) |
| of which diff-diff | 58.6 [55.0, 62.0] (20) | 41.4 [36.5, 46.9] (20) | 32.9 [29.2, 37.3] (20) | 44.3 [40.5, 47.8] (60) |
| Hand-written estimates | 0.1 [0.0, 0.1] (20) | 0.2 [0.0, 0.5] (20) | 0.0 [0.0, 0.0] (20) | 0.1 [0.0, 0.2] (60) |
| Post-fit results | 8.2 [5.5, 12.2] (20) | 4.4 [3.4, 5.8] (20) | 4.3 [3.2, 5.8] (20) | 5.6 [4.5, 7.3] (60) |
| Alternatives tried, judged | 20.4 [18.9, 21.8] (20) | 14.3 [13.0, 15.9] (20) | 14.2 [12.8, 15.8] (20) | 16.3 [15.2, 17.4] (60) |
| Fits the recorder may have missed, judged (only to check by hand) | 0.0 [0.0, 0.0] (20) | 0.2 [0.0, 0.6] (20) | 0.0 [0.0, 0.0] (20) | 0.1 [0.0, 0.2] (60) |
| Failed calls | 0.2 [0.0, 0.8] (20) | 0.3 [0.0, 0.8] (20) | 0.2 [0.0, 0.6] (20) | 0.2 [0.0, 0.5] (60) |
| Refused design steps | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (60) |
| Unfinished calls | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (20) | 0.7 [0.5, 0.8] (20) | 0.2 [0.1, 0.3] (60) |
| Processes with an estimation call | 3.5 [3.0, 4.0] (20) | 2.9 [2.2, 3.9] (20) | 5.5 [4.8, 6.2] (20) | 3.9 [3.5, 4.4] (60) |
| Processes where the agent opened a ledger | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (60) |

### Why results are missing from the ledger (share of misses)

|  | silent | project | lock | all |
|---|---|---|---|---|
| another package | 83% [50%, 100%] (3) | 0% [0%, 0%] (3) | 0% [0%, 0%] (11) | 15% [0%, 32%] (17) |
| hand-written | 17% [0%, 50%] (3) | 78% [33%, 100%] (3) | 0% [0%, 0%] (11) | 17% [2%, 34%] (17) |
| a diff-diff function the ledger does not cover | 0% [0%, 0%] (3) | 0% [0%, 0%] (3) | 0% [0%, 0%] (11) | 0% [0%, 0%] (17) |
| no ledger open | 0% [0%, 0%] (3) | 22% [0%, 67%] (3) | 100% [100%, 100%] (11) | 69% [45%, 88%] (17) |
| a ledger was open, but not for that thread | 0% [0%, 0%] (3) | 0% [0%, 0%] (3) | 0% [0%, 0%] (11) | 0% [0%, 0%] (17) |
| the fit ended after its ledger closed | 0% [0%, 0%] (3) | 0% [0%, 0%] (3) | 0% [0%, 0%] (11) | 0% [0%, 0%] (17) |
| none of these | 0% [0%, 0%] (3) | 0% [0%, 0%] (3) | 0% [0%, 0%] (11) | 0% [0%, 0%] (17) |

### Headline in the ledger (runs)

|  | silent | project | lock | all |
|---|---|---|---|---|
| computed afterwards from other results | 20: 100% [84%, 100%] | 19: 95% [76%, 99%] | 3: 15% [5%, 36%] | 42: 70% [57%, 80%] |
| recorded with its number | 0 | 0 | 17: 85% [64%, 95%] | 17: 28% [19%, 41%] |
| recorded without its number | 0 | 1: 5% [1%, 24%] | 0 | 1: 2% [0%, 9%] |

### Source of the headline (runs)

|  | silent | project | lock | all |
|---|---|---|---|---|
| computed from package results | 20: 100% [84%, 100%] | 19: 95% [76%, 99%] | 3: 15% [5%, 36%] | 42: 70% [57%, 80%] |
| diff-diff | 0 | 1: 5% [1%, 24%] | 17: 85% [64%, 95%] | 18: 30% [20%, 43%] |

### The section of `report()` in the report (runs)

|  | silent | project | lock | all |
|---|---|---|---|---|
| not called | 20: 100% [84%, 100%] | 0 | 0 | 20: 33% [23%, 46%] |
| whole | 0 | 20: 100% [84%, 100%] | 20: 100% [84%, 100%] | 40: 67% [54%, 77%] |

### That section against the recorded fits (runs)

|  | silent | project | lock | all |
|---|---|---|---|---|
| fits are missing | 0 | 0 | 1: 5% [1%, 24%] | 1: 2% [0%, 9%] |
| no section | 20: 100% [84%, 100%] | 0 | 0 | 20: 33% [23%, 46%] |
| up to date | 0 | 20: 100% [84%, 100%] | 19: 95% [76%, 99%] | 39: 65% [52%, 76%] |

### The fit marked as presented (runs)

|  | silent | project | lock | all |
|---|---|---|---|---|
| a marked fit has its numbers | 0 | 1: 5% [1%, 24%] | 17: 85% [64%, 95%] | 18: 30% [20%, 43%] |
| no section | 20: 100% [84%, 100%] | 0 | 0 | 20: 33% [23%, 46%] |
| the marked fits have other numbers | 0 | 19: 95% [76%, 99%] | 3: 15% [5%, 36%] | 22: 37% [26%, 49%] |

### Design lock (runs)

|  | silent | project | lock | all |
|---|---|---|---|---|
| made after an estimate had started | 0 | 0 | 17: 85% [64%, 95%] | 17: 28% [19%, 41%] |
| made in time and fitted | 0 | 0 | 3: 15% [5%, 36%] | 3: 5% [2%, 14%] |
| not tried | 20: 100% [84%, 100%] | 20: 100% [84%, 100%] | 0 | 40: 67% [54%, 77%] |

### Headline and lock (runs)

|  | silent | project | lock | all |
|---|---|---|---|---|
| computed afterwards | 0 | 0 | 3: 15% [5%, 36%] | 3: 5% [2%, 14%] |
| no locked fit | 20: 100% [84%, 100%] | 20: 100% [84%, 100%] | 0 | 40: 67% [54%, 77%] |
| the locked analysis | 0 | 0 | 17: 85% [64%, 95%] | 17: 28% [19%, 41%] |

### Records of the project ledger (runs)

|  | silent | project | lock | all |
|---|---|---|---|---|
| intact | 0 | 20: 100% [84%, 100%] | 20: 100% [84%, 100%] | 40: 67% [54%, 77%] |
| not applicable | 20: 100% [84%, 100%] | 0 | 0 | 20: 33% [23%, 46%] |

### Differences between groups

|  | groups | difference | blocks with both | a difference? |
|---|---|---|---|---|
| Coverage: all packages | project - silent | +1 points [-0, +2] | 20 | not settled |
| Coverage: all packages | lock - silent | -6 points [-9, -2] | 20 | yes |
| Coverage: all packages | lock - project | -6 points [-10, -3] | 20 | yes |
| Coverage: diff-diff only | project - silent | -0 points [-1, +0] | 20 | not settled |
| Coverage: diff-diff only | lock - silent | -6 points [-10, -3] | 20 | yes |
| Coverage: diff-diff only | lock - project | -6 points [-10, -3] | 20 | yes |
| Coverage: with hand-written estimates | project - silent | +0 points [-1, +2] | 20 | not settled |
| Coverage: with hand-written estimates | lock - silent | -5 points [-9, -2] | 20 | yes |
| Coverage: with hand-written estimates | lock - project | -6 points [-9, -2] | 20 | yes |
| Share made outside diff-diff (with hand-written) | project - silent | -0 points [-2, +1] | 20 | not settled |
| Share made outside diff-diff (with hand-written) | lock - silent | -1 points [-2, +0] | 20 | not settled |
| Share made outside diff-diff (with hand-written) | lock - project | -1 points [-1, +0] | 20 | not settled |
| Alternatives reported, judged | project - silent | +18 points [+11, +25] | 20 | yes |
| Alternatives reported, judged | lock - silent | +15 points [+7, +23] | 20 | yes |
| Alternatives reported, judged | lock - project | -2 points [-5, +0] | 20 | not settled |
| Alternatives in the author's own text, judged | project - silent | +14 points [+1, +25] | 20 | yes |
| Alternatives in the author's own text, judged | lock - silent | +15 points [+7, +22] | 20 | yes |
| Alternatives in the author's own text, judged | lock - project | +0 points [-6, +10] | 20 | not settled |
| Results mentioned in the report, mechanical | project - silent | +52 points [+46, +59] | 20 | yes |
| Results mentioned in the report, mechanical | lock - silent | +46 points [+39, +53] | 20 | yes |
| Results mentioned in the report, mechanical | lock - project | -6 points [-9, -3] | 20 | yes |
| The same with random numbers (chance) | project - silent | +20 points [+11, +29] | 20 | yes |
| The same with random numbers (chance) | lock - silent | +10 points [+3, +16] | 20 | yes |
| The same with random numbers (chance) | lock - project | -10 points [-18, -3] | 20 | yes |
| Agent ledgers that were read out | project - silent | - | 0 | not settled |
| Agent ledgers that were read out | lock - silent | - | 0 | not settled |
| Agent ledgers that were read out | lock - project | - | 0 | not settled |

### Headline estimates across identical runs

| group | unit | runs | lowest | median | highest | distinct, 2 digits | 3 digits |
|---|---|---|---|---|---|---|---|
| silent | elasticity | 20 | -0.0745 | -0.03989 | 0.0284 | 11 (30% at the top value) | 12 (30% at the top value) |
| project | elasticity | 20 | -0.09603 | -0.03898 | 0.03501 | 13 (20% at the top value) | 13 (20% at the top value) |
| lock | elasticity | 3 | -0.04211 | -0.039 | -0.03896 | 2 (67% at the top value) | 2 (67% at the top value) |
| lock | proportional change per event | 17 | -0.01338 | -0.008016 | -0.004248 | 10 (41% at the top value) | 11 (41% at the top value) |
| all | elasticity | 43 | -0.09603 | -0.039 | 0.03501 | 18 (26% at the top value) | 21 (23% at the top value) |
| all | proportional change per event | 17 | -0.01338 | -0.008016 | -0.004248 | 10 (41% at the top value) | 11 (41% at the top value) |

### Without the rule that a loop counts once

|  | silent | project | lock | all |
|---|---|---|---|---|
| Coverage, every loop result counted | 97% [94%, 100%] (20) | 100% [99%, 100%] (20) | 94% [90%, 97%] (20) | 97% [95%, 98%] (60) |
| Coverage, per call | 98% [95%, 100%] (20) | 100% [100%, 100%] (20) | 83% [76%, 90%] (20) | 94% [90%, 97%] (60) |
| Outside diff-diff, every loop result counted | 3% [0%, 6%] (20) | 1% [0%, 1%] (20) | 0% [0%, 0%] (20) | 1% [0%, 2%] (60) |
| Mentioned in the report, loops included | 43% [34%, 52%] (20) | 100% [100%, 100%] (20) | 94% [91%, 96%] (20) | 79% [71%, 86%] (60) |

### Attempts

- finished: 60
- silent: 20 attempts, 20 runs used, 0 missing
- project: 20 attempts, 20 runs used, 0 missing
- lock: 20 attempts, 20 runs used, 0 missing
- cost at API prices: $53.22; median 2.2 minutes (over all groups)
- runs whose agent looked at the recorder or its log: 0
- recorder errors: 0; capped call sites: 0
- runs with no Python process in the log: 0; processes that were cut off: 13; forked workers, whose end is not known: 0
- log lines lost: 0; ledger entries with no matching call: 0
- to check by hand for fits the recorder may have missed: block 15, `project` (usable judge answers for 60 of 60 runs)
- reports to read by hand, with no mechanical score because it may misread a table: none
- results without a readable pair: 8
- second judge on 15 runs: same unit 100%, mean gap in the reported share 6%
