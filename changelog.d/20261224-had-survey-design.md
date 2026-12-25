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
  Every unit in the panel now needs valid strata, PSU and FPC values.
- **HAD Stute pretests return NaN when one bootstrap multiplier drives the test**: the p-value would not
  depend on the data. This is the case when all tested units with non-zero residuals are in one PSU, or
  in singleton strata under `lonely_psu="remove"` or `"certainty"`. They also return NaN when every
  bootstrap statistic is zero because the PSUs of each stratum contribute alike. The tests warn
  and the multi-period workflow verdict is inconclusive.
- **HAD accepts categorical unit columns on pandas 2**: units dropped by the staggered filter, or
  without a positive dose, stayed as empty categories and valid panels were rejected.

### Added
- **`lonely_psu="adjust"` with singleton strata on the HAD simultaneous band and Stute pretests**,
  which raised `NotImplementedError`. The band is withheld with a warning when the design has no
  survey degrees of freedom (one PSU in every stratum), as pointwise inference is. Prefer it for the Stute tests: under `"remove"` and
  `"certainty"` they reject a true null too often when singletons are common, and now warn.
- **Warning for few tested PSUs in the HAD Stute pretests**: under a survey design, tested units in fewer
  than 10 PSUs draw one `UserWarning` per call, because the tests can then reject too often or hardly
  ever. P-values are unchanged.

### Documentation
- Size study of the HAD Stute pretests under survey designs (Methodology Registry).
