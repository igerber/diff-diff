### Behavioral Changes
- **`HADPretestReport` verdict and summary wording**: the two-period
  verdict now ends "(paper step 2 needs an earlier pre-period than the
  two-period panel has; run the event-study workflow on a multi-period
  panel)", the survey-design verdict suffix reads "linearity-conditional
  verdict; QUG is not run under survey designs", and the summary note reads
  "(QUG step skipped - not available under survey designs)". Code that
  matched the old substrings must update. The verdict logic is unchanged.

### Changed
- **Error, warning and guidance text**: messages from `SpilloverDiD`,
  `TwoStageDiD`, `HeterogeneousAdoptionDiD` and its pretests,
  `bias_corrected_local_linear`, the report helpers, `practitioner_next_steps`
  and about 30 other modules no longer cite internal milestone names,
  ledger ids, tracking files or promises of future work; each says what is
  not supported and what to use instead. Exception types, warning categories
  and the conditions that raise them are unchanged.
- **`practitioner_next_steps` HAD survey guidance corrected**: the step-3
  guidance said stratified `SurveyDesign(strata=...)` designs raise on the
  pretest workflow and that weighted fits could be passed via `survey=` /
  `weights=`. Strata are supported; the workflow takes `survey_design=`
  only. The guidance now names the designs that still raise: replicate
  weights, `lonely_psu='adjust'` with singleton strata, `trends_lin=True`
  under survey weighting on the event-study path (all `NotImplementedError`),
  and a non-pweight `weight_type` or a zero weight on a retained unit
  (`ValueError`).

### Testing
- **Runtime-text guard**: `tests/test_runtime_text_internal_language.py`
  scans every non-docstring string constant in `diff_diff` with the shared
  internal-language patterns, which gain tracking-file (`ROADMAP.md`),
  ledger-row, hyphenated milestone, "removed at <version>" and
  future-release / follow-up promise forms.
