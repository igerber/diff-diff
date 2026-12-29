### Fixed
- **`ContinuousDiD` leaves treated units with a missing dose out of the whole
  fit, with a warning.** They were left out of their (g, t) cells silently, while
  under a `survey_design` their weight still counted in the cohort masses, so the
  same panel gave different aggregates with no survey design and with equal
  survey weights. Fits without a survey design do not change (input contract
  IC-26). Fixes #983.
