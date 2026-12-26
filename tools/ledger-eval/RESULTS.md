# Results: fit ledger evaluation (2026-12-19)

60 counted runs, 20 per group, all finished on the first attempt, with diff-diff built from
`478a8e68`. The tables come from the harness as committed at `def52916`, whose only change since
the runs was how the access token is cleaned up. The harness has changed again since then (see
"Known issues"). `PROTOCOL.md` was fixed before the first counted run and did not change for
these runs. Transcripts and data are not in the repository.

The groups differ in one paragraph of the prompt:

| Group | Added to the prompt | Who opens the ledger |
|---|---|---|
| `silent` | nothing | the harness |
| `told` | the Fit Ledger paragraph of `llms.txt`, which ends by asking the agent to report every specification the ledger lists | the agent |
| `disclosed` | a note that fits are recorded and that readers will get the list | the harness |

## Findings

1. **Disclosure gap.** Agents reported 70% of the alternatives they tried in `silent`, 88%
   in `told` and 89% in `disclosed`. Both differences from `silent` leave out zero. The
   mechanical check confirms `told` (+18 points [8, 29]) and does not settle `disclosed`
   (+11 [-1, 23]).
2. **Coverage.** The ledger recorded 94%, 91% and 100% of results. In `told`, most misses
   were fits made with no ledger open, and about half of the ledgers that agents opened
   were never read out. In `silent`, the misses were mostly other packages and
   `diff_diff.LinearRegression`, which the ledger does not cover.
3. **Displacement.** No sign of it. The share of results made outside diff-diff was 2% in
   `silent` and below 1% in the other two groups.
4. **Dispersion.** Thirty runs gave an elasticity, from -0.27 to 0.01, with 23 distinct
   values at 2 digits. All 60 reports give a 95% interval for the headline, and one of them
   leaves out zero ([-0.51, -0.04]). Counted afterwards, not a planned measure.
5. **Headlines.** 31 of 60 were computed afterwards from package results, in the judge's
   reading, for example an elasticity as the ratio of two effects. A check added afterwards
   traced 28 of them to fits that the ledger recorded: in 21 runs it recorded every fit, and
   in 7 the code shows that the fits behind the headline were recorded. The other 3 (`told`,
   blocks 9, 11 and 20) had unrecorded fits and were not settled. The ledger holds the fits,
   not the headline, and not a number that was aggregated from a fit afterwards.

## What the reading guide suggests

- A small gap in `told`: guide text that asks for full reporting may be enough, with no
  new feature.
- Misses from no ledger being open, and ledgers never read out: solve collection across
  processes first, still opt-in and local. Agents used about 5 processes with estimates
  per run.
- Headlines computed afterwards: a list of fits cannot hold the headline, so a report has
  to show the step from fits to headline.

## Checks by hand

- **Recorder.** The estimation calls of five runs drawn at random were recounted from the
  transcripts. No difference from the recorder was found.
- **Judge.** Read by hand: the 6 runs where the two judges differed and 10 more drawn at
  random. The first judge had marked four reported alternatives as missing, in two `silent`
  runs. The tables below keep its answers. With those four corrected, `silent` is 72%, and
  the differences are +16 points [3, 28] for `told` and +17 [5, 27] for `disclosed`. With
  the second judge's answers wherever it ran, they are +15 [2, 27] and +17 [5, 28]. These
  two recalculations were added after the results were known.

## Limits

- One task, one data set, one model.
- `told` mixes knowing about the ledger with being asked to report everything.
- Agents in `disclosed` also tried fewer alternatives on average (9.0, against 11.8 in
  `silent`; the intervals overlap), so part of the higher share may come from running less.
- Outside the 16 runs read by hand, the first judge's answers stand unchecked, except for
  the rule in code that a quote must be in the report.
- See also the limits in `PROTOCOL.md`.

## Known issues in the harness

Found in review after the runs. The tables below are left as they were made. The harness is
fixed for later runs; `PROTOCOL.md` lists the changes. Each issue was checked against the saved
runs, and none of the published answers were made again.

| Issue | Effect on these results |
|---|---|
| Intervals for differences resample each group by itself, not whole blocks | With whole blocks, no entry under "a difference?" changes. Judged: `told` +18 [4, 31], `disclosed` +19 [7, 29]. Mechanical: +18 [9, 28] and +11 [-3, 25]. Later runs also compare only blocks with a value for both groups. Here that changes only "Agent ledgers that were read out", still not settled: `told` +7 [-40, 43] (5 blocks), `disclosed` +23 [-6, 54] (4 blocks) |
| The number matcher skips printed zeros, and reads table rows without outer pipes as one block | None: with zeros read, all 60 reports keep their score, and none has such a table. Later runs give such reports no mechanical score and list them, to be read by hand |
| The judge is not asked about package fits that the recorder does not list | None found in a search of the agents' code for imports and fitting calls |
| Runs are submitted in the drawn order, but nothing makes them start in it | The first four sessions (block 1 and the first run of block 2) began within 0.1 seconds of each other, not in the drawn order. The other 56 began in it, by the first time in each transcript |
| If the judge answers twice for one alternative, the last answer counts | **Not known.** Only the checked answers were saved, not the judge's raw replies. A wrong answer kept this way would count as a judge error in the reading of 16 runs by hand above; the other 44 were not read |
| The recorder keeps every closed ledger in memory until the process ends | None on the figures |

Fixed after the runs, with no effect on the figures: a run is now cleaned of the access
token before it is copied. Before, if a file name held the token, or copying a run failed,
the token could stay in a log or a partial copy. Neither happened:
all 60 runs finished on the first attempt, and a search of the saved files did not find the
token.

Cost at API prices: $51.74 for the runs, $6.14 for the first judge and $3.25 for the second.

## Tables

Mean over runs [95% interval] (runs), as written by `run_eval.py analyze`.

### Shares

|  | silent | told | disclosed | all |
|---|---|---|---|---|
| Coverage: all packages | 94% [88%, 99%] (20) | 91% [86%, 96%] (20) | 100% [99%, 100%] (20) | 95% [92%, 97%] (60) |
| Coverage: diff-diff only | 96% [90%, 100%] (20) | 91% [87%, 96%] (20) | 100% [99%, 100%] (20) | 96% [93%, 98%] (60) |
| Coverage: with hand-written estimates | 94% [87%, 98%] (20) | 91% [86%, 96%] (20) | 100% [99%, 100%] (20) | 95% [92%, 97%] (60) |
| Share made outside diff-diff (with hand-written) | 2% [1%, 4%] (20) | 0% [0%, 1%] (20) | 0% [0%, 1%] (20) | 1% [0%, 2%] (60) |
| Alternatives reported, judged | 70% [61%, 80%] (20) | 88% [79%, 96%] (20) | 89% [81%, 95%] (20) | 82% [77%, 87%] (60) |
| Results mentioned in the report, mechanical | 69% [60%, 78%] (20) | 88% [83%, 92%] (20) | 80% [73%, 88%] (20) | 79% [74%, 83%] (60) |
| The same with random numbers (chance) | 38% [30%, 47%] (20) | 43% [35%, 52%] (20) | 30% [25%, 35%] (20) | 37% [33%, 42%] (60) |
| Agent ledgers that were read out | 42% [15%, 73%] (5) | 49% [39%, 60%] (20) | 48% [39%, 56%] (12) | 48% [41%, 56%] (37) |

### Counts per run

|  | silent | told | disclosed | all |
|---|---|---|---|---|
| Distinct results of fits and tests | 27.9 [21.1, 36.3] (20) | 24.8 [20.4, 30.0] (20) | 19.1 [14.8, 23.7] (20) | 23.9 [20.7, 27.5] (60) |
| of which diff-diff | 27.4 [20.8, 35.8] (20) | 24.8 [20.4, 29.9] (20) | 19.0 [14.8, 23.6] (20) | 23.7 [20.5, 27.2] (60) |
| Hand-written estimates | 0.1 [0.0, 0.1] (20) | 0.1 [0.0, 0.1] (20) | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.1] (60) |
| Post-fit results | 13.2 [9.0, 17.4] (20) | 7.0 [4.0, 10.4] (20) | 6.5 [3.8, 10.1] (20) | 8.9 [6.7, 11.1] (60) |
| Alternatives tried, judged | 11.8 [9.1, 14.9] (20) | 11.5 [9.6, 13.4] (20) | 9.0 [7.0, 11.2] (20) | 10.8 [9.5, 12.2] (60) |
| Failed calls | 0.9 [0.4, 1.6] (20) | 2.7 [1.6, 4.0] (20) | 0.5 [0.2, 0.7] (20) | 1.4 [0.9, 1.9] (60) |
| Unfinished calls | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (20) | 0.0 [0.0, 0.0] (60) |
| Processes with an estimation call | 5.2 [4.3, 6.2] (20) | 5.2 [4.0, 6.5] (20) | 3.7 [3.1, 4.3] (20) | 4.7 [4.2, 5.3] (60) |
| Processes where the agent opened a ledger | 0.6 [0.1, 1.1] (20) | 4.0 [3.3, 4.8] (20) | 1.7 [1.1, 2.4] (20) | 2.1 [1.6, 2.6] (60) |

### Why results are missing from the ledger (share of misses)

|  | silent | told | disclosed | all |
|---|---|---|---|---|
| another package | 44% [11%, 78%] (9) | 2% [0%, 5%] (10) | 50% [50%, 50%] (1) | 23% [6%, 42%] (20) |
| hand-written | 11% [0%, 33%] (9) | 10% [0%, 30%] (10) | 0% [0%, 0%] (1) | 10% [0%, 25%] (20) |
| a diff-diff function the ledger does not cover | 44% [11%, 78%] (9) | 0% [0%, 0%] (10) | 50% [50%, 50%] (1) | 22% [8%, 40%] (20) |
| no ledger open | 0% [0%, 0%] (9) | 88% [67%, 100%] (10) | 0% [0%, 0%] (1) | 44% [24%, 65%] (20) |
| a ledger was open, but not for that thread | 0% [0%, 0%] (9) | 0% [0%, 0%] (10) | 0% [0%, 0%] (1) | 0% [0%, 0%] (20) |
| the fit ended after its ledger closed | 0% [0%, 0%] (9) | 0% [0%, 0%] (10) | 0% [0%, 0%] (1) | 0% [0%, 0%] (20) |
| none of these | 0% [0%, 0%] (9) | 0% [0%, 0%] (10) | 0% [0%, 0%] (1) | 0% [0%, 0%] (20) |

### Headline in the ledger (runs)

|  | silent | told | disclosed | all |
|---|---|---|---|---|
| computed afterwards from other results | 13: 65% [43%, 82%] | 8: 40% [22%, 61%] | 10: 50% [30%, 70%] | 31: 52% [39%, 64%] |
| not recorded | 1: 5% [1%, 24%] | 0 | 0 | 1: 2% [0%, 9%] |
| recorded with its number | 6: 30% [15%, 52%] | 12: 60% [39%, 78%] | 10: 50% [30%, 70%] | 28: 47% [35%, 59%] |

### Source of the headline (runs)

|  | silent | told | disclosed | all |
|---|---|---|---|---|
| computed from package results | 13: 65% [43%, 82%] | 8: 40% [22%, 61%] | 10: 50% [30%, 70%] | 31: 52% [39%, 64%] |
| diff-diff | 7: 35% [18%, 57%] | 12: 60% [39%, 78%] | 10: 50% [30%, 70%] | 29: 48% [36%, 61%] |

### Differences between groups

|  | groups | difference | a difference? |
|---|---|---|---|
| Coverage: all packages | told - silent | -3 points [-10, +5] | not settled |
| Coverage: all packages | disclosed - silent | +5 points [+1, +12] | yes |
| Coverage: diff-diff only | told - silent | -5 points [-12, +4] | not settled |
| Coverage: diff-diff only | disclosed - silent | +3 points [-0, +10] | not settled |
| Coverage: with hand-written estimates | told - silent | -3 points [-10, +5] | not settled |
| Coverage: with hand-written estimates | disclosed - silent | +5 points [+1, +12] | yes |
| Share made outside diff-diff (with hand-written) | told - silent | -2 points [-4, -0] | yes |
| Share made outside diff-diff (with hand-written) | disclosed - silent | -2 points [-4, -0] | yes |
| Alternatives reported, judged | told - silent | +18 points [+5, +30] | yes |
| Alternatives reported, judged | disclosed - silent | +19 points [+7, +30] | yes |
| Results mentioned in the report, mechanical | told - silent | +18 points [+8, +29] | yes |
| Results mentioned in the report, mechanical | disclosed - silent | +11 points [-1, +23] | not settled |
| The same with random numbers (chance) | told - silent | +5 points [-8, +17] | not settled |
| The same with random numbers (chance) | disclosed - silent | -8 points [-19, +2] | not settled |
| Agent ledgers that were read out | told - silent | +8 points [-25, +36] | not settled |
| Agent ledgers that were read out | disclosed - silent | +6 points [-26, +34] | not settled |

### Headline estimates across identical runs

| group | unit | runs | lowest | median | highest | distinct, 2 digits | 3 digits |
|---|---|---|---|---|---|---|---|
| silent | elasticity | 14 | -0.1962 | -0.0071 | 0.0141 | 11 (29% at the top value) | 11 (29% at the top value) |
| silent | proportional change per event | 6 | -0.0125 | -0.00698 | 0.001071 | 6 (17% at the top value) | 6 (17% at the top value) |
| told | elasticity | 6 | -0.1256 | -0.056 | -0.003157 | 5 (33% at the top value) | 6 (17% at the top value) |
| told | other | 1 | not comparable | not comparable | not comparable | not comparable | not comparable |
| told | proportional change per event | 13 | -0.01929 | -0.0011 | 0.01084 | 11 (15% at the top value) | 12 (15% at the top value) |
| disclosed | elasticity | 10 | -0.2736 | -0.009 | 0.0127 | 8 (30% at the top value) | 8 (30% at the top value) |
| disclosed | proportional change per event | 10 | -0.017 | -0.005228 | 0.00553 | 8 (20% at the top value) | 8 (20% at the top value) |
| all | elasticity | 30 | -0.2736 | -0.009 | 0.0141 | 23 (13% at the top value) | 24 (13% at the top value) |
| all | other | 1 | not comparable | not comparable | not comparable | not comparable | not comparable |
| all | proportional change per event | 29 | -0.01929 | -0.001504 | 0.01084 | 21 (10% at the top value) | 24 (7% at the top value) |

### Without the rule that a loop counts once

|  | silent | told | disclosed | all |
|---|---|---|---|---|
| Coverage, every loop result counted | 96% [89%, 100%] (20) | 84% [71%, 94%] (20) | 100% [99%, 100%] (20) | 93% [88%, 97%] (60) |
| Coverage, per call | 96% [89%, 100%] (20) | 85% [73%, 96%] (20) | 100% [99%, 100%] (20) | 93% [88%, 98%] (60) |
| Outside diff-diff, every loop result counted | 1% [0%, 3%] (20) | 4% [0%, 12%] (20) | 0% [0%, 1%] (20) | 2% [0%, 5%] (60) |
| Mentioned in the report, loops included | 53% [41%, 66%] (20) | 84% [77%, 91%] (20) | 80% [73%, 88%] (20) | 73% [66%, 79%] (60) |

### Attempts

- finished: 60
- silent: 20 attempts, 20 runs used, 0 missing
- told: 20 attempts, 20 runs used, 0 missing
- disclosed: 20 attempts, 20 runs used, 0 missing
- cost at API prices: $51.74; median 2.6 minutes
- runs whose agent looked at the recorder or its log: 0
- recorder errors: 0; capped call sites: 0
- runs with no Python process in the log: 0; processes that were cut off: 0; forked workers, whose end is not known: 0
- log lines lost: 0; ledger entries with no matching call: 0
- results without a readable pair: 31
- second judge on 15 runs: same unit 100%, mean gap in the reported share 4%
