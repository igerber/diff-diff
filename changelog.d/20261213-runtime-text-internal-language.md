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
  and a non-pweight `weight_type` or a weight that is zero or varies
  within a retained unit (`ValueError`). The event-study guidance also
  states that on a staggered panel the fit keeps the last cohort plus
  never-treated units and resolves the survey design on those rows, so
  when that drops whole PSUs or strata, survey SEs, bands and pretest
  p-values no longer follow the full design. Both step-3 paths also say
  that under a census design (FPC equal to the sampled PSU count in every
  stratum) the Stute p-values are not calibrated.
- **`ChangesInChanges` heavy-ties warning corrected**: it no longer says
  the estimate is one endpoint of the Athey-Imbens Section 4
  discrete-outcome bounds (a QDiD estimate can fall outside them, and the
  plug-in CiC estimate can be inconsistent when control CDFs tie across
  periods). It now says the continuous machinery and its bootstrap
  inference assume continuous outcomes and that discrete outcomes in
  general identify only bounds.

### Testing
- **Runtime-text guard**: `tests/test_runtime_text_internal_language.py`
  scans every non-docstring string constant in `diff_diff` with the shared
  internal-language patterns, which gain tracking-file (`ROADMAP.md`),
  ledger-row, hyphenated milestone, "removed at <version>" and
  future-release / follow-up promise forms.
