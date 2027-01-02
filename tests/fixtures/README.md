# Test fixtures

## `codex_stderr_0_*.txt` - sanitized codex exec stderr transcripts

Event-structure transcripts of `codex exec` (codex-cli 0.162.1 and 0.172.0)
used by `tests/test_openai_review.py` to pin the `call_codex` session parser
against the live stderr format:

- `codex_stderr_0_162_1.txt` - the 2026-10 control-arm harness smoke
  (`run_eval.py smoke`, gpt-5.6-sol @ xhigh, isolated `CODEX_HOME`): 8 shell
  commands, no non-shell event.
- `codex_stderr_0_162_1_websearch.txt` - the step-0 web-search probe
  (gpt-6-astra @ xhigh, prompt asking for a web search then `echo ok`, empty
  `--cd` dir): codex printed `web search: <query>` PREFIX lines, so the
  `session_other_events` counter uses `OTHER_EVENT_PREFIX_RE` as well as the
  bare-word `OTHER_EVENT_HEADERS` set.
- `codex_stderr_0_172_0.txt` - the 2026-11 re-pin check on codex-cli 0.172.0:
  an off-corpus review of merged PR #841's diff with the CI prompt shape
  (`ci_prompt.build_ci_prompt` + `call_codex`, gpt-6.2-sol @ xhigh, isolated
  `CODEX_HOME`): 22 shell commands and 10 `web search:` lines. The `exec` /
  start-line / status-line / `web search:` format is unchanged from 0.162.1.
  Non-empty web-search queries are replaced by `<QUERY REDACTED>`.

A committed transcript keeps ONLY the event structure: every event-header line
(`codex`, `exec`, `user`, `thinking`, `tokens used`, `web search: ...`, any
other bare-word header), every `exec` START line (`<shell> -lc '...' in <cwd>`,
command text kept so the parser test is real) and every STATUS line
(` succeeded in Nms:` etc.). Every other run of consecutive lines is collapsed
into ONE placeholder named by the header that precedes it: `<PROMPT REDACTED>`
after `user` (the prompt echo carries the case diff), `<TEXT REDACTED>` after
`codex`/`thinking` (review prose), `<OUTPUT REDACTED>` after a status line
(command output), `<OTHER REDACTED>` otherwise (harness logging, token counts).
Absolute paths in the kept lines are rewritten to `<PATH>`. Line counts
therefore differ from the raw transcript; header, start and status counts do
not, which is all the fixture tests assert. The sanitizer is a one-off snippet
run in the authoring session (not committed code); re-create a fixture by
capturing `2> <file>` from a real run and applying the same rules.

There is deliberately NO 0.153.4 transcript: the format was first observed on
that CLI, which is no longer installed. The live pin is 0.172.0; the 0.162.1
transcripts stay as regression cases for the same parser.

## `v4_aggregate_oracles.json` - pre-removal aggregation oracles (4.0 PRs 3a-3c)

Numeric reference for `tests/test_aggregate_contract.py`, captured by
`tests/_capture_v4_aggregate_oracles.py` on the UNMODIFIED tree at the commit
named in `provenance.captured_at_head` - i.e. while the deprecated fit-time
`fit(aggregate=...)` / `fit(balance_e=...)` route still existed and could serve
as an independent second implementation of every aggregation surface. Layout:

- `analytic` - per estimator, the `fit(aggregate="all")` (ContinuousDiD:
  `"eventstudy"`) and `balance_e=1` surfaces on every design arm the contract
  file exercises. The NumPy and Rust captures agreed to rtol 1e-12 /
  atol 1e-13, so one copy is stored; the post-fit kit recompute must reproduce
  it after the removal.
- `boot` - keyed by weight backend (`"numpy"` / `"rust"`, the
  `effective_weight_backend()` vocabulary), because the seeded multiplier
  stream differs per backend: the fit-time bootstrapped surfaces the CS/EDiD
  replays and the Imputation/TwoStage/ContinuousDiD relays must reproduce, plus
  the overall quintets of bootstrapped PLAIN fits, which the always-on surface
  materialization must leave unchanged. A pin whose backend key is absent skips.

Rows are stored as `{label: {effect, se, t_stat, p_value, ci_lo, ci_hi,
n_obs|n_groups, df_used, cband_lo/hi}}` with NaN serialized as `null` (the file
is written by the script's `dump_fixture()`: sorted keys, one indent level per
nesting level, every leaf row / label list / matrix row on one line); labels
are stringified numbers (`repr(float)` for fractional horizons). Every
event-study bundle also carries `ref_labels`, the labels the post-fit container
marks `is_reference` (the legacy zero-count sentinel rows where the post-fit
route was closed at capture): the contract test pins reference MEMBERSHIP
against it, so a surface that mis-marks an estimated horizon as reference
fails instead of having that row skipped. Re-capturing
on a post-removal tree is NOT a substitute: the fit-time route is gone, so
nothing independent remains to disagree with. The ImputationDiD
`pretrends_all` lanes (analytic and boot) were captured under the 3.x
`df_convention="residual"` default (lead rows at t(residual df)); since the
4.0 flip to `"cluster"` (item 7a) the contract tests fit those lanes with
`df_convention="residual"` explicitly, so the oracle numbers are untouched.

**EfficientDiD re-baseline (`provenance.rebaselines.EfficientDiD`).** The
EfficientDiD arms no longer hold the original capture. Three corrections to the
ESTIMATOR moved its numbers: PT-All stacks one never-treated moment instead of
one per baseline, covariate-path scores are centred as in the paper's Eq 3.10,
and PT-All drops a cohort with no pre-treatment period. None of them touches
the aggregation layer this fixture pins, so the arms were re-baselined from the
current public API (`fit()` + `results.aggregate()`) by
`tests/_recapture_v4_edid_oracles.py`, once per weight backend:

- on the parent of the corrections, its `--check` reproduced every stored
  EfficientDiD leaf at the contract tolerances on both backends (largest
  relative difference 5.7e-13), which is the evidence that the routine captures
  what the original oracle captured;
- it rewrites numeric leaves only (`effect / se / t_stat / p_value / ci_lo /
  ci_hi` and the `overall` six) and refuses to write if a row label set, a
  null pattern or any other estimator's subtree would change; `ref_labels`,
  counts, `df_used` and `event_study_df` are carried over verbatim;
- the analytic section agrees across backends at rtol 1e-12; bootstrap point
  estimates are equal across backends except on `covariates_all` (Cholesky vs
  LU ridge solve), and `stratified_psu_survey_all` is identical in every leaf.

For these arms the fixture is therefore a regression pin of the corrected
estimator, with the aggregation equivalence established by the original capture
plus the pre-correction `--check`. A future change to the EfficientDiD
estimator repeats the same two steps (`--check` before, `--write` after).

The record of that re-baseline is now `EfficientDiD.moments_and_centring`. The
current `EfficientDiD` record is the second one, for #1367: PT-All standard errors
use weights estimated without the unit, cluster or PSU, and the analytical
inference a t reference with its own degrees of freedom per row. `--check`
reproduced every leaf on the parent commit on both backends, no point estimate
moved, and `df_used` of the group rows is rewritten as well.

**ContinuousDiD re-baseline (`provenance.rebaselines.ContinuousDiD`).** Four
ContinuousDiD analytic arms (`survey_tsl_eventstudy`,
`survey_zero_dose_drop_eventstudy`, `replicate_healthy_eventstudy`,
`replicate_dropped_eventstudy`) no longer hold the original capture. They were
captured while the estimator's analytical survey standard errors applied the
survey weights twice (the per-unit influence functions already carry them, and
the Taylor-linearization and replicate routes weighted them again). The fix
does not touch the point estimates or the aggregation layer, so
`tests/_recapture_v4_cdid_oracles.py` rewrote only the inference leaves:

- on the pre-fix source its `--check` reproduced every leaf of the four arms
  exactly (largest relative difference 0);
- `--write` refuses unless every fresh point estimate (`effect`, `overall.att`)
  matches the stored one at the contract tolerance, keeps the stored point
  estimates verbatim, and refuses any non-finite leaf, any label-set,
  `ref_labels` or `event_study_df` change, and any change outside the four arms,
  so only `se / t_stat / p_value / ci_lo / ci_hi` moved;
- the analytic section is backend-independent: one write, then `--check` passes
  under both backends. The other ten ContinuousDiD arms are unchanged.

`survey_zero_dose_drop_eventstudy` was re-baselined a second time
(`provenance.rebaselines["ContinuousDiD.zero_dose_domain"]`) when the estimator
started keeping its zero-dose treated units in the survey variance design at zero
weight (domain estimation). Those units sit alone in their PSUs, so the arm's PSU
count and survey df change: the run used `--arms survey_zero_dose_drop_eventstudy
--allow-df --record-key ContinuousDiD.zero_dose_domain`, the pre-fix `--check`
again matched every leaf exactly, and only the inference leaves and
`event_study_df` (102 to 106) moved. The other three arms still match.

**ContinuousDiD cohort-share re-baseline
(`provenance.rebaselines["ContinuousDiD.share_variance"]` and
`provenance.rebaselines["bootstrap.continuous_share_variance"]`).** ContinuousDiD's
aggregate standard errors now include the sampling variability of the cohort
shares and, for overall ACRT, of the treated dose mix. Every arm with two or more
treated cohorts and a finite standard error moved: ten of the 14 analytic arms
(`tests/_recapture_v4_cdid_oracles.py`, which now covers all 14) and both bootstrap
arms in both backend sections (`tests/_recapture_v4_survey_boot_oracles.py`).
Inference leaves only:

- on the pre-fix source `--check` reproduced every arm of both routines on both
  backends;
- with the two new terms set to zero, the corrected source reproduces the old
  values too (largest relative difference 5.7e-14), so the moves come from the new
  terms alone;
- the single-cohort arms, the arm with no post-treatment cells and the arm with an
  undefined replicate variance did not move.

A future change to ContinuousDiD's inference repeats the same steps.

**ContinuousDiD jackknife re-baseline
(`provenance.rebaselines["ContinuousDiD.jackknife"]`).** Under strata, `fpc`, PSUs or
replicate weights the overall ATT and the event study take a delete-one-PSU jackknife
(REGISTRY ContinuousDiD Note #21). Only the inference leaves of `survey_tsl_eventstudy`,
`survey_zero_dose_drop_eventstudy`, `replicate_healthy_eventstudy` and
`replicate_dropped_eventstudy` were rewritten, by the same routine with
`--record-key ContinuousDiD.jackknife`. `--check` passed on the unmodified source, and with
the jackknife switched off the changed source reproduces the old values.

**Survey multiplier-bootstrap re-baseline
(`provenance.rebaselines["bootstrap.survey_centering"]`).** The survey
multiplier bootstrap now centers its PSU multipliers within strata and rescales
them by `sqrt(n_h / (n_h - 1))` (one implicit stratum when the design has none),
so the bootstrap variance equals the Taylor design variance. Every bootstrap arm
whose fit takes the PSU multiplier path moved, in both backend sections:
CallawaySantAnna `psu_cluster_all`, `stratified_survey_all`, `fpc_survey_all`
and `unbalanced_all`; EfficientDiD `stratified_psu_survey_all` and
`fpc_survey_all`; ImputationDiD `survey_tsl_all` and `survey_tsl_plain_overall`.
`tests/_recapture_v4_survey_boot_oracles.py` rewrote them, once per backend:

- its leaf walker is the inverse of the contract test's oracle assertions, so it
  writes exactly the leaves those assertions read; on the pre-fix source its
  `--check` reproduced every registered arm on both backends;
- it writes only inference leaves (`se / t_stat / p_value / ci_lo / ci_hi`,
  `cband_lo / cband_hi`, `cband_crit_value`, the `event_study_vcov` entries) and
  refuses if a point estimate, count, label set, `ref_labels`, vcov index or
  null pattern would change, if a leaf is infinite, or if any arm outside
  `--arms` moved;
- EfficientDiD `clustered_all` and `survey_weights_all` are registered as
  controls (neither takes the PSU path) and matched before and after; the
  stratified arms draw through the portable generator and are identical across
  the two backend sections. The SE moves match the algebra: `sqrt(7/6)` (+8.0%)
  for the 7-PSU arms, `sqrt(20/19)` (+2.6%) for the 20-PSU EfficientDiD FPC arm,
  under 1% for the unit-PSU arms, and up to 20% on the stratified arm.

**EfficientDiD cohort-share bootstrap re-baseline
(`provenance.rebaselines["bootstrap.efficient_share_variance"]`).** The overall
and event-study multiplier bootstrap of EfficientDiD now perturbs the combined
cell and cohort-share score, as its analytical standard errors do. All ten
EfficientDiD bootstrap arms moved, in both backend sections;
`tests/_recapture_v4_survey_boot_oracles.py`, which now covers all ten, rewrote
their inference leaves after its `--check` had reproduced every arm on the
pre-fix source under both backends. The group rows, the point estimates and the
analytic section did not move.

**EfficientDiD cluster and weights-only bootstrap re-baseline
(`provenance.rebaselines["bootstrap.efficient_cluster_centering"]`).** EfficientDiD now
draws centered multipliers under a bare `cluster=` and under weights-only designs too
(issue #1445). `clustered_all` and `survey_weights_all`, the controls of the re-baseline
above, moved in both backend sections; `tests/_recapture_v4_survey_boot_oracles.py`
rewrote their inference leaves after its `--check` had reproduced every arm on the
pre-fix source under both backends. The SE moves are `sqrt(40/39)` (+1.3%, 40 clusters)
and `sqrt(120/119)` (+0.4%, 120 units). No other arm moved.

**EfficientDiD covariance divisor re-baseline
(`provenance.rebaselines["EfficientDiD.covariance_divisor"]`).** Without
covariates, the within-group covariances behind the efficient weights no longer
depend on the unit of `pweight` and `aweight`. Only the arms with unequal survey
weights moved, in the analytic and both bootstrap sections: point estimates by at
most 0.002 standard errors, standard errors by at most 0.07%.
`tests/_recapture_v4_edid_oracles.py --check` had reproduced every arm on the
source before the change under both backends; the other arms keep their digits.
`survey_weights_all` was written again in both bootstrap sections after the
re-baseline above, because both changes move it.

**ImputationDiD and TwoStageDiD first-stage re-baseline
(`provenance.rebaselines["first_stage_stop"]`).** The first stage of both estimators
now iterates further, which moves point estimates by up to about 2e-11, towards the
exact least-squares solution, and the standard errors computed from them (replicate
weights, bootstrap, ImputationDiD's variance) by as little.
`tests/_recapture_v4_imputation_oracles.py` rewrote those leaves and their t-statistics
after its `--check` had reproduced the estimates and inference of every arm on the
pre-change source under both backends. Counts, degrees of freedom and the event-study
covariance did not change; the contract tests compare them. It refuses a move above 1e-10 and any change of a label or null. The `replicate_cohort_zero` arms, which no test reads, are untouched.

## `v4_twfe_event_study_oracles.json` - TWFE event-study decoupling oracles (4.0 PR 4c-i)

Numeric reference for `tests/test_twfe_event_study_decoupling.py`, captured by
`tests/_capture_v4_merge_mpd_oracles.py` on the UNMODIFIED tree at the commit
named in `provenance.captured_at_head` (`68e383bd`, origin/main at the PR 4c-i
branch cut) - i.e. while `TwoWayFixedEffects.fit(..., event_study=True)` still
built its surface through an internal `MultiPeriodDiDResults` and
`results_base._from_mpd`, and while `MultiPeriodDiD` still existed as the
independent twin of every lane. Per-lane capture SHAs: 11 lanes at `68e383bd`
(top-level `provenance`), the two cluster + hc2_bm lanes at `d45d5316`
(`provenance.lane_additions`). The two unit-clustered analytical lanes
(`pooled_cluster_unit`, `within_cluster_unit`) were captured under the 3.x
`df_convention="residual"` default; since the 4.0 flip to `"cluster"` (item
7a) their lane definitions and `echo.twfe_ctor` carry
`"df_convention": "residual"` explicitly - a metadata-only change, no
numeric field was touched. Layout:

- `provenance` - capture SHA, `diff_diff.__version__`, weight backend,
  numpy/scipy/pandas/python versions, plus `lane_additions.<lane>` with the
  same fields for lanes spliced in later (`--lanes ... --merge-into`): the two
  cluster + hc2_bm lanes (`pooled_cluster_hc2_bm`, `within_cluster_hc2_bm`)
  were captured at `d45d5316` by PR 4c-ii, still on a tree with the live
  MultiPeriodDiD twin, to pin the clustered CR2 Bell-McCaffrey bypass before
  that PR pruned the core's post-average block and deleted MultiPeriodDiD.
- `lanes.<name>` - one entry per lane of
  `tests/helpers/twfe_es_oracle_lanes.py::LANES` (pooled default / explicit
  cluster / hc2_bm / cluster + hc2_bm; within + explicit cluster / hc2
  carve-out / cluster + hc2_bm / Conley / survey TSL / survey JK1 replicates;
  string period labels; a non-suffix partition; a rank-deficient NaN post
  period). Each carries `echo` (the
  lane's panel name, constructor and fit kwargs and survey label - the test
  asserts it equals the live lane, so an edited lane fails as lane drift, not
  as a numeric regression) and `twfe` (every `dataclasses.fields(EventStudyResults)`
  value of the TWFE event-study surface). The `mpd_twin` half that the
  68e383bd / d45d5316 captures also recorded was pruned in PR 4c-ii along with
  `MultiPeriodDiD` itself; the `twfe` records are byte-identical to the
  originals.

Arrays are stored as `{"dtype": <numpy dtype string>, "values": [...]}` (the
real dtype, e.g. `"<i8"`, `"<f8"`, `"<U2"`, `"|b1"`; 2-D arrays as nested
lists) with NaN serialized as `null`; tuples as lists; scalars verbatim. The
NumPy and Rust captures agreed to rtol 1e-12 / atol 1e-13 (CI bounds 1e-9),
so one copy is stored. The consumer checks `t_stat` against the bound those
tolerances imply for a ratio, `atol (1 + |t|) / se + 2 rtol |t|`, not a flat
atol: Linux OpenBLAS and Windows drift 1.6e-13 / 2.4e-13 from the macOS
Accelerate capture on the rank-deficient lane's near-zero effect (`se` 0.29),
where `att` and `se` each pass at atol 1e-13. Re-running the capture script on
a post-4c-ii tree is a RE-BASELINE of the current code, not an oracle:
`MultiPeriodDiD`, the independent twin, is gone, so nothing independent
remains to disagree with. Re-capture only to deliberately re-baseline after an
intended numeric change, and say so in the commit.
