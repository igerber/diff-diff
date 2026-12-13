### Fixed
- **SpilloverDiD event-study reference period with anticipation**: the
  reference was `-1 - anticipation` on a clock already measured from
  `g - anticipation`, so anticipation shifted it twice (calendar
  `g - 1 - 2 * anticipation`). It is now `-1` on that clock, calendar
  `g - 1 - anticipation`, the period `TwoStageDiD`'s unbinned event study
  also omits. With
  `anticipation > 0`, `reference_period` is now `-1`, the stage-2 regression
  omits that event-time bin's dummy instead (shown as a zero reference row), and
  `horizon_max >= 1` is accepted for any anticipation (previously
  `horizon_max < 1 + anticipation` raised). Fits with `anticipation=0` are
  unchanged. A fit in which no treated row survives stage 1 now raises an
  identification error instead of an internal numpy error.
- **SpilloverDiD diagnostics with anticipation**: `DiagnosticReport` and the
  event-study plot split SpilloverDiD's
  pre/post periods at event time `-anticipation`, although SpilloverDiD
  already measures event time from `g - anticipation`. The parallel-trends
  test dropped estimable leads in `[-anticipation, -1]` (and could report a
  verdict from a subset of them), heterogeneity counted those leads as
  post-treatment effects, and the plot left them unshaded. The split is now
  at `0` for SpilloverDiD, and a fit whose leads all fall in the omitted
  reference bin gets a skip reason that names `horizon_max`.
- **SpilloverDiD standard errors no longer depend on row order**: the stage-1
  fixed-effect basis used by the GMM-corrected sandwich had no intercept, so
  it omitted the constant direction and the result depended on which unit
  and period came first in the data. On a 4-unit, 2-period panel, moving one
  unit's rows to the front changed the default CR1 SE from 0.882 to 0.588.
  The basis now includes an intercept, as in `TwoStageDiD`, on every variance
  path (HC1, CR1, Conley, survey). Point estimates are unchanged.
- **dCDH no longer claims R parity for its multi-switch filter**: the
  `drop_larger_lower` docstring and the drop warning said the default matches
  R `DIDmultiplegtDYN`. It does not: Python drops every group whose treatment
  changes more than once, while R's default keeps binary `0 -> 1 -> 0` groups.
  The texts and the published guides now describe the difference;
  `drop_larger_lower=False` turns the filter off. Behaviour is unchanged.

### Documentation
- **Published pages describe current behaviour only**: removed internal
  process language from the `.rst` pages on Read the Docs (plan ledger ids,
  milestone and PR names, pointers to unpublished tracking files and paper
  reviews, "queued / follow-up" promises, source line references), across
  34 pages. Limits are stated as what is not supported and what happens;
  version history a reader needs moved into `versionchanged` boxes; raw
  Methodology Registry paths became links.
- **SpilloverDiD API page restructured**: the development-log section became
  Variance estimation, Event-study mode, Survey designs and Limitations, with
  every formula, reduction property and restriction kept. Two stale entries
  were removed (`DiagnosticReport` already runs on Conley x survey fits), and
  the limits list now also names `vcov_type="hc3"` and `covariates=`, which
  raise.

### Testing
- **Internal-language guard for the `.rst` pages**: new
  `tests/test_docs_internal_language.py`, run in the docs-tests lane, fails on
  the removed vocabulary. Its pattern table, `tests/_internal_language.py`, is
  shared with the tutorial conventions guard.
