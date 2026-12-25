### Fixed
- **EfficientDiD bootstrap: the overall and event-study standard errors now include the
  sampling variability of the cohort shares**, as the analytical ones do. Before, with two or
  more treated cohorts whose effects differ, they were usually too small: 0.072 against a true
  spread of 0.141 in a simulation with effects of 1 and -1.5, where the 95% interval covered
  69% of the time (now 94%). With strata that mix cohorts they could be too large. This
  applies to `EfficientDiD(n_bootstrap=...).fit(...)` and to `aggregate("event_study")` on its
  result. Cell and group standard errors and fits with one treated cohort do not change. A bootstrapped fit saved
  by an earlier release refuses `aggregate("event_study")` with a request to refit if it has
  two or more treated cohorts.
- **EfficientDiD with analytic weights** (`SurveyDesign(weight_type="aweight")`): cell and group
  standard errors under Taylor linearization now weight each unit's score once, as the overall
  effect, replicate designs and the bootstrap already did. Before, the same estimate could have
  a different standard error as a cell and as the overall effect (0.223 and 0.112 in one 2x2).
  Probability and frequency weights are not affected.
- **EfficientDiD(pt_assumption="post")**: when no cohort has its baseline period
  `g - 1 - anticipation` in the data, the error now names the missing periods instead of only
  "Could not estimate any group-time effects".
