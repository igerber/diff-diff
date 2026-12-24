### Behavioral Changes
- **HAD Stute pretests ignore `fpc`**: `stute_test`, `stute_joint_pretest`, `joint_pretrends_test`,
  `joint_homogeneity_test` and `did_had_pretest_workflow` no longer shrink the bootstrap by the finite
  population correction, so their p-values change for designs with `fpc` and equal the p-values
  without it. The null is about the process that generated the outcomes; with the correction the tests
  rejected a true null 34% to 51% of the time at the 5% level with half of the PSUs sampled, and
  automatically under a census. The estimator's own inference still uses `fpc`.

### Fixed
- **`HeterogeneousAdoptionDiD` keeps the full survey design on staggered panels**: the event-study
  filter (last cohort plus never-treated) removed earlier-cohort units before the survey design was
  resolved, so their PSUs and strata left the SEs, `df_survey`, the FPC sampling fractions, the
  simultaneous band and the pretest bootstrap. The retained units are now a domain of the full design.
  Point estimates are unchanged; survey SEs, bands and p-values change on staggered panels (3 strata
  of 30 PSUs with 10 earlier-cohort units each, `fpc=60`: first-horizon SE 0.86 before, 0.74 now).
  Every unit in the panel now needs valid design columns.
- **HAD Stute pretests without bootstrap variation return NaN**: when the staggered filter leaves only
  units of singleton strata under `lonely_psu="remove"` or `"certainty"`, the tests reported
  `p = 1/(B+1)` without a warning. They now warn and return a NaN p-value.

### Added
- **`lonely_psu="adjust"` with singleton strata on the HAD simultaneous band and Stute pretests**,
  which raised `NotImplementedError`. Prefer it for the Stute tests: under `"remove"` and
  `"certainty"` they reject a true null too often when singletons are common, and now warn.

### Documentation
- Size study of the HAD Stute pretests under survey designs (Methodology Registry).
