### Documentation
- **HAD tutorials 20, 21 and 22 rebuilt**: all three are committed with their
  outputs, describe the target and the paper's Assumptions 3, 5 and 6 correctly,
  and use simulated data on which the standard errors are meaningful.
  - Tutorial 21 now says that the linearity test decides whether a two-way fixed
    effects regression could be used, and that HAD itself does not need linearity.
  - Tutorial 22 is a new example: a stratified sample, drawn from a simulated country
    whose true effect is known, in which the unweighted
    estimate misses the population effect and the weighted one covers it. It no
    longer claims that PSU clustering raises HAD's standard error by about 10%.
- **`HeterogeneousAdoptionDiD` standard errors, two documented problems
  (continuous designs)**: the API page and the Methodology Registry now describe
  when the standard error is too large (a steep dose effect with few units) and
  when it can be far too small (similar doses within clusters, which neither
  `cluster=` nor `survey_design=` corrects), with a rough check for each.
- **`HeterogeneousAdoptionDiD` simultaneous band in small samples**: the API page and
  the Methodology Registry now state that, with a few hundred units, a 95% band covers
  all horizons less often than 95% (about 80% to 86% of simulated panels at 250 units).
- **Weighted Average Slope wording**: the guides, API page and
  `practitioner_next_steps()` text no longer describe the estimate as a slope "at
  the dose support boundary". It is an average slope relative to the lowest dose.
