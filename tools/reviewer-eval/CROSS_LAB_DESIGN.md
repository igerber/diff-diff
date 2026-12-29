# Cross-lab reviewer evaluation: design

Status: agreed design, 2026-12-24. The harness exists (`cross_lab/`, see the README). No case has been
written and nothing has been scored. The harness facts are from this repository. Prices and vendor terms were read from the vendors' pages on the same date.

## 1. The question

Should the local AI code reviewer stay on GPT-6.2 Sol, move to another model, or get a second
reviewer from another lab?

- **In scope:** the local pre-PR review (`.claude/scripts/openai_review.py`, agentic backend, fresh
  review).
- **Out of scope:** the CI review and the plan review. The CI review uses the same criteria, so the
  result informs it, but moving it needs another workflow and API key. Plan review is a different
  task and needs its own cases.

The harness in this folder has only compared OpenAI models, all run by Codex. A comparison across
labs needs three new things: a runner per lab, cases that do not favor one lab, and graders from
more than one lab.

## 2. Candidates

| Arm | Model | Runner | Effort | Input / output, USD per 1M tokens |
|---|---|---|---|---|
| control | `gpt-6.2-sol` | Codex CLI | xhigh (production) | 2 / 10 |
| neon | `gemini-4-neon` | Antigravity CLI (`agy`) | xhigh | 3 / 15 |
| carbon | `gemini-4-carbon` | Antigravity CLI (`agy`) | high (its highest level) | 4 / 20 |
| opus | `claude-opus-5-6` | Claude Code | xhigh | 4 / 20 |

- Google's Gemini CLI is not an option. Its README says not to use it to benchmark Gemini models and
  points to `agy` for Gemini 4.
- `gpt-6.3-astra` is left out to save money. An earlier Astra, `gpt-6-astra`, was rejected in October on
  one regression (`campaigns/2026-10-gpt6-VERDICT.md`).
- An arm is a model together with its runner. The result says which reviewer to use here. It does not
  rank the models in general.

## 3. Equal conditions

Every arm gets:

- **The same prompt:** the one the local review sends today, built by the same code. It is identical for
  every arm, and its hash is stored with each review. The prompt was developed with OpenAI
  models, which favors them. That is accepted, because it is what a switch would start from, and it
  is stated in the verdict.
- **The same files:** a new repository without diff-diff's history. Its first commit is the base version
  without this folder and the saved review logs in `tests/fixtures/`. Its second is the proposed
  change, under a neutral message. Removing the corpus from a normal clone is not enough, because the
  answers stay readable in the Git history. The harness checks that the files on disk and the diff in
  the prompt agree. This also closes the ways to the answer key that remain in the main harness: the shared Git
  objects and refs, the corpus in the enclosing checkout, and the commit message of the case.
- **The same backlog text:** the production prompt includes the open backlog issues, and a current list
  could name the very bug a case contains. Every arm gets the prompt's `UNAVAILABLE` form instead.
- **The same limits:** read-only access, no reads outside the clone, no outside writes, a clean home
  folder with no personal settings, memory, MCP servers or app connectors, no subagents, and the same
  time limit.
- **The same sandbox:** one macOS sandbox of ours around the whole program. macOS does not allow a second
  one inside it, so the vendors' own sandboxes are off. The network is closed except for a local proxy,
  which lets through only the hosts of that vendor's models and login, and logs every host asked for.
- **No web access,** for any arm. The fixes for the real bugs are public, and blocking diff-diff's own
  pages would not stop search snippets and copies. Production reviews do use the web, so this is a
  difference from real use and is stated in the verdict.

A preflight check proves each limit for each runner before any case is run. It tries the forbidden
action, confirms that the same action works outside the sandbox, and tells a refusal from an unrelated
error. It also shows, on a public case with an added file, a deletion and a changed function, that the
runner sees the changed files and that the known answer appears nowhere in its input. A marker placed
in the removed corpus must be impossible to find from inside the review, Git objects included.

`agy` reports a refused tool call on stderr and still exits 0, so its runner captures both output
streams and never relies on the exit status alone.

What the sandbox does not cover: a reviewer's shell commands can reach the vendor's own model host, and
can read the copy of the login that this review uses. Section 11 has one more, for `agy`.

## 4. Cases

### The existing 11 cases

They and their answers are public in this repository, so a model may have seen them. They are used to
test the runners and are not scored in the cross-lab result.

The 13 tasks of `tools/model-eval` are not reused either: they test whole sessions, not reviews.

### New cases

| | Pilot, per lab | Full campaign, per lab | Reserve, per lab |
|---|---|---|---|
| Real bug: a PR state just before the bug was found | 1 | 4 | 1 |
| Planted bug: a new defect put into a real change | 1 | 4 | 1 |
| Clean change: no known defect | 1 | 4 | 1 |
| **All three labs together** | **9** | **36** | **9** |

The three sets do not overlap, and each is frozen in its own manifest before any candidate sees it.
Both pilot bugs of each lab, and at least 6 of its 8 bugs in the full campaign, change an estimator or
inference. That is where a second reviewer would run (section 12), so 6 of 6 pilot bugs and at least 18
of 24 scored bugs count toward that question. The same goes for the clean change of each lab in the
pilot and at least 3 of its 4 in the full campaign, so false blockers are measured there too.

At least 2 of the 8 bugs of each lab in the full campaign are P0, and at least one of those changes an
estimator or inference. With fewer than 6 P0 bugs in the scored set, the campaign cannot replace the
control.

Pilot cases are never scored in the full campaign, because they help choose the finalists. Only the 9
pilot cases are written before the decision to go on.

- **Authors:** one OpenAI, one Google and one Anthropic model, each in a fresh session.
- **Same brief for all.** It gives the case format, quotas, difficulty targets and allowed sources. It
  does not say which models will be compared, or how any model did before. Authors are not shown this
  document, the existing cases or earlier verdicts. A model always knows its own lab, so authoring is
  blind to the comparison, not to identity.
- **Real bugs** come from fixes merged as late as possible. The verdict lists each candidate's
  published training cutoff next to the case dates.
- **Planted bugs** are new, so no published fix exists for them.
- **No case is chosen or dropped because of how a candidate did on it.**

### Acceptance

1. A test fails with the bug and passes without it. For a bug in text, the key quotes the source that
   proves it wrong.
2. The key names the file, the symbol, the defect, the lowest acceptable severity and whether the defect
   warrants blocking (P0 or P1), and says whether the case changes an estimator or inference.
3. A model from each of the other two labs, given the key, tries to show that the case is wrong,
   ambiguous, or given away by its wording. Every objection is tested by running code where possible.
4. For a clean change, the same two models look for real defects. A confirmed one disqualifies it.
5. The same two models search the exact prompt and both versions of the files for text that gives the
   answer away, such as a `TODO.md` row or a comment that describes the defect. The text is removed
   before any arm sees the case, or the case is rejected.
6. The maintainer settles what is still disputed. A case that fails twice goes back to its author's
   lab for a replacement of the same type.

### What stays private

This repository is public. Case contents, keys, review texts and author sessions stay out of git, in
the maintainer's archive with an off-machine backup. Git gets counts, case ids that reveal nothing,
hashes, grades without quotes, and the verdict.

The reserve is not used in this campaign. A later one brings it in, retires the same number of used
cases, and adds newly written ones to refill it.

## 5. Grading

- **Panel:** one grader per lab, and all three grade every review. Giving each arm a different panel
  would let a strict or lenient grader decide the winner. As a check against graders favoring their own
  lab, every comparison is also computed three more times, each time without one lab's grader for all
  arms. If that changes a passed test, the maintainer decides. It can never turn a failed test into a
  pass.
- A session that wrote or checked a case does not grade it.
- **Catches:** caught, partial or missed, as in `GRADING_RUBRIC.md`, plus the severity the review gave.
  A catch counts only at or above the key's lowest acceptable severity. The current rubric and verdict
  code ignore this, so a P0 bug reported as P3 counts as caught today.
- **False blockers:** every P0 or P1 finding on every case is checked, not only on clean ones as today.
  Calling a known defect P0 or P1 when the key says it does not warrant blocking is a false blocker,
  even though the defect counts as caught.
- **Unlisted findings:** a P0 or P1 finding that is not in the key is checked twice: is the defect real,
  and does it warrant blocking? Code findings are checked by running code; findings about text or method
  can be settled by the diff or a cited source. If either answer is no, it is a false blocker, so a real
  but minor defect reported as P0 counts against the reviewer, as it does for defects in the key. Real
  defects are also reported separately.
- **Clean cases:** graders pass on every finding that may be a real defect, whatever severity the review
  gave it, and it is checked without the model's name. If the defect is real, the case leaves the
  clean-case summary for every arm. The severity plays no part in that. It matters only for the separate
  question of whether a P0 or P1 on that defect was a false blocker. No case is withdrawn after the
  reviews have started, and every other finding on it still counts as usual.
- **Disagreements** within the panel go to the maintainer, who sees the review without the model's name.
- **Blinding:** model, lab and tool names are masked. Style can still give a model away, so each grader
  also guesses the lab. The verdict reports how often the guesses were right.
- **Grader check:** before the campaign, each grader grades prepared good and bad reviews with known
  answers. A grader that gets a clear example wrong is not used. The examples include:
  - a P0 bug reported as P3, and a P2 bug reported as P0;
  - a false P0 next to a valid catch;
  - a real unlisted P2 reported as P0;
  - a valid unlisted P1 that is proven by a cited source;
  - a real unlisted defect next to two false P1s.

## 6. What is measured

1. **Catch rate** on known bugs, averaged over two repeats.
2. **False blockers:** wrong P0 or P1 findings per review, and for a second reviewer per *pair* of
   reviews.
3. **Value as a second reviewer:** bugs caught by the control or the candidate, compared with bugs
   caught by *two runs of the control*. Any second run finds something extra, so comparing with one
   run would overstate the benefit. Only cases that change an estimator or inference count
   here, for extra catches and for false blockers. The two pairs are built the same way for every case: the control's first and
   second run, against the control's first run and the candidate's first run. The findings of a pair
   are merged, and one that both reviews raise counts once, for catches and for false blockers.
4. **Home advantage:** catch rate by author lab and candidate lab. If a candidate's lead comes only
   from cases written by its own lab, it does not count as a lead.
5. **Cost and time** per review.

## 7. Pilot, then full campaign

### Pilot

9 cases x 4 arms x 2 repeats = 72 reviews.

The pilot is exploratory and cannot change the reviewer. It answers whether the method works. It
continues to the full set only if:

- all runners pass the preflight check;
- no more than 2 of the 9 cases need replacing;
- all three graders agree on at least 80% of the grades;
- the cases separate good reviews from poor ones: neither every arm catches every bug, nor none does;
- the maintainer's time for disputes stays under 2 hours.

It also picks up to two finalists to run against the control:

- **one as a replacement:** the best catch rate, then false blockers, then cost;
- **one as a second reviewer:** the most bugs caught beyond two runs of the control, then false blockers,
  then cost.

One candidate can take both places. The campaign then has two arms instead of three. With only 6 bugs
this is a weak filter, so the choice and its reasons are recorded.

### Full campaign

36 cases x 3 arms x 2 repeats = 216 reviews, or 144 if one candidate takes both places. 24 of the 36
cases contain a bug.

The campaign makes exactly two tests, whatever the number of finalists: the replacement finalist's catch
rate against the control, and the second-reviewer finalist's extra catches against two runs of the
control. Each can trigger only its own action, and each uses a 2.5% threshold. The chance of wrongly
finding a better catch rate in either test is therefore at most 5%, if both tests are valid. That
covers catch rates only. The other conditions of the decision rule (false blockers, missed P0 bugs,
home advantage, cost) are observed results on few cases, without an error guarantee, and the verdict
says so. It also gives the number of P0 bugs in the scored set and how many of them each arm missed.

The chance that the replacement test detects a real improvement in catch rate, from a simulation with
assumed variation between bugs and models (one-sided paired t-test with one value per bug, two
repeats). `cross_lab_power.py` holds the assumptions, the test and the seed, and prints these figures:

| Real improvement | 24 bugs, 2.5% threshold (full campaign) | 6 bugs, 5% threshold (pilot size) |
|---|---|---|
| none (simulated false alarm rate) | 2.45% | 4.59% |
| 10 points | 19% | 11% |
| 20 points | 60% | 23% |
| 30 points | 93% | 42% |

These are planning estimates for this test under the assumed variation. They suggest that the full
campaign finds large differences and will often miss small ones. Candidates are compared
with the control case by case, and the two repeats count as two measurements of one case, not as two
cases. The simulation is rerun with the variation seen in the pilot, and also covers the
second-reviewer test on its smaller set of bugs, before the rule is fixed.

The t-test here is a stand-in for planning, not the campaign's test. With 24 bugs its false alarm rate is
only close to the threshold, and it can be about twice as high when one reviewer wins often by a little
and loses rarely by a lot. So each test that is registered must first be shown to keep its threshold at
the campaign's sample size, for both kinds of comparison and for uneven differences like that one. A
test that does not is replaced or given a stricter threshold.

### Decision rule (shape)

The numbers, the exact tests and the merging rules are set after the pilot and registered on a frozen
commit before the full campaign. If both tests pass, the maintainer chooses.

- **Replace** the control if the candidate's catch rate is reliably higher, it raises no more false
  blockers, it does not miss more P0 bugs, and the lead holds on cases written by other labs.
- **Add** the candidate as a second reviewer if the pair catches clearly more than two runs of the
  control, at an acceptable cost in time and money, and the pair raises no more false blockers than two
  runs of the control, or only slightly more, by a margin registered in advance.
- **Keep** the control otherwise.

The rule in `DECISION_RULE.md` rejects a candidate for one regression on any bug. That suits
successive models from one lab on 10 bugs. With 24 bugs and different labs, chance alone would trigger
it often, so it is not carried over.

## 8. Cost and time

No past run recorded token use, so these are planning figures. They assume 1.2M cached input tokens,
150K new input tokens and 25K output tokens per review.

| | Per review | Pilot (18 reviews per arm) |
|---|---|---|
| control | about $0.75 | about $13 |
| neon | about $1.00 | about $18 |
| carbon | about $1.35 | about $24 |
| opus | about $1.50 | about $27 |
| **Total** | | **about $82** |

- These are API prices, used to compare the arms. All of them can run on subscriptions, where the reviews
  use up allowance instead: ChatGPT, Claude, and Google AI Pro, which is the new one.
- The reviews of the full campaign (72 per arm) come to about $125 to $160 with one finalist and $225 to
  $260 with two: $54 for the control plus $72 to $108 per finalist.
- Not included: writing, checking and grading the cases. Each is measured on the first pilot case and
  listed separately.
- The last campaign averaged about 4 minutes per review. At that speed, with four at a time, the pilot
  reviews take about 75 minutes. The speed of the new runners is unknown, and a subscription's usage
  limits may spread them over several days.
- One off-corpus review per arm replaces these figures with measured ones, with cache reads, cache
  writes and reasoning tokens recorded separately. The updated estimate goes to the maintainer before
  the pilot starts.
- That trial ran on 2026-12-25 (`README.md`, "Cross-lab harness"): $0.53 for the control, $2.36 for opus, $3.34
  for neon and $4.32 for carbon, in 5 to 19 minutes. At those figures the pilot reviews cost about $190 and take
  about 4.5 hours, four at a time. One review per arm is a rough basis.
- The 11 public cases ran on 2026-12-25 and 26, one review per arm and case: $0.44 per review for the control,
  $1.54 for opus, $2.25 for neon and $3.77 for carbon. At those figures the pilot reviews cost about $145 and
  take about 2.5 hours, four at a time. The reviews of the full campaign come to about $145 to $305 with one
  finalist and $305 to $465 with two. These figures replace the ones above. They cover finished reviews only, not
  repeats after a usage limit, and not grading.

## 9. Data and accounts

Authors, checkers and graders see private cases before any candidate does, so this applies to every
provider and every role. Before the first private case is written, a table records for each of them the
account type, whether the data may be used to improve models, how long it is kept, and what may be sent.
A role handles private cases only if its account is confirmed not to use the data to improve models.
Otherwise it works only on public ones.

- **OpenAI and Anthropic:** on subscriptions, use of data for model improvement is an account setting. A
  clean local home folder does not change it, so the maintainer checks it in each account.
- **Google:** `agy` signs in with a personal Google AI subscription, Pro at first. The plan includes Neon and Carbon;
  a trial of it does not. It has a five-hour and a weekly limit whose sizes Google does not publish, so
  the pilot measures how many reviews fit. AI Pro was too small for the 11 public cases. The top plan, in
  use since 2026-12-26, was enough for the last 12 of those reviews (`README.md`). Buying extra credits stays off, so the subscription price is
  the most that can be spent.
- **Google's data setting:** under the Antigravity terms, usage data is used to improve Google's products
  unless the user opts out. The opt-out is the "Enable Telemetry" setting, which is saved with the
  account. It is turned off and checked before any private case is sent.
- **Google, second choice:** a paid Gemini API key, if the subscription's limits are too small. `agy`
  accepts one. Two things have to be settled first:
  - *Privacy.* Google's API terms say that paid prompts and responses are not used to improve its
    products. But with a key there is no signed-in account, so the telemetry setting may not apply to
    what `agy` itself collects. Until that is confirmed, this route handles public cases only.
  - *Spending.* The limit is $75 for the pilot. At the measured costs the 36 Gemini reviews of the pilot come to
    about $108, so this covers only a part of them; a full pilot on a key needs a new limit first. Google's own cap can be overshot, because billing lags.
    So the key belongs to a separate project, and the harness keeps its own account. The key stays with
    a small local program that every model call has to pass; the reviewer never holds it. Before it
    passes a call on, it sets aside the most that this call can cost: the counted input at the full
    price, plus the output limit that it sets on the call. A call that does not fit in what is left of
    the $75 is refused, and that stops the review. When the answer arrives, the real cost replaces the
    amount set aside. If the cost is unknown, the full amount stays charged. A review already running
    can therefore not pass the limit. A review also starts only if a high estimate for it still fits.
    The API-key route stays closed until this is built and tested.
- **What is sent:** the repository at a public commit, the case's change and the review prompt. Keys go
  only to the checkers and graders. Session transcripts, memory files and personal details go to
  nobody.
- **Credentials** are never logged. Each runner gets its own copy of a login or key, which is deleted
  afterwards.

## 10. Work plan

1. **Harness PR:** runners for Claude Code and `agy`, the local-prompt variant, isolated clones, the
   preflight check and token recording. Every public case is built and checked without a model, and one
   merged pull request is reviewed by each arm. The 11 public cases ran after the merge (`README.md`). Cases outside git can be loaded
   and checked; reviewing them stays refused until a later PR.
2. **Cases:** the brief, then 9 pilot cases, written and checked outside git.
3. **Grading code:** section 5 as code, with the lowest acceptable severity for a catch, false blockers
   on every case and three graders, and the switch that allows reviews of private cases.
4. **Pilot,** on a frozen local commit.
5. **Decision point:** the maintainer decides whether to go on, and sets the rule's numbers.
6. **Full campaign,** then one PR with the record and the verdict.
7. **Switch PR,** if the result calls for one: a new backend for the local review.

Reused: the run matrix, result store, resume, sealed blinding and campaign ledger here and in
`tools/eval_core`; the sandbox, Claude runner, outside-write block and preflight pattern in
`tools/model-eval`. Its clones keep the history up to the base commit, so they are not reused.
Issue #1084 lists gaps in that preflight; the parts reused here are fixed first.

## 11. Known limits

- A model and its runner are tested together, so a weak result may come from the runner.
- The prompt was tuned on OpenAI models.
- Reviews run without web access and without the backlog list, unlike in production.
- All cases come from one Python statistics library.
- Two repeats show large instability, not small.
- `agy` has no setting that turns web search off, only a hook that refuses each call. If the hook fails,
  one search query can reach Google before the runner stops the review. That review does not count.
- `agy` needs `www.googleapis.com` for a check of the account. That host serves other Google services too,
  so a shell command of its reviews could reach those.
- Masking cannot fully hide a model's style.
- Vendors change models and tools, so a result holds for the versions it records.

## 12. Decisions

Made by the maintainer on 2026-12-24:

1. **Second reviewer:** only for changes to estimators and inference, if the pair catches clearly more.
2. **Arms:** the control, Neon, Carbon and Opus. Astra is left out.
3. **Web access:** off for every arm, with the limit for `agy` in section 11.
4. **Google:** paid access is approved, by subscription if possible and otherwise by API key with a limit of
   $75 for the pilot.
