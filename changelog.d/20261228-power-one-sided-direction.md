### Fixed
- **`PowerAnalysis.sample_size()` warns when the effect is against the direction of a one-sided test**:
  it reported a sample size and the target power, although the power for such an effect stays below `alpha`
  at every sample size. The warning names the direction of the test. `sample_size_curve()` warns too, and so does
  `power()`, whose result also holds a required sample size. The numbers do not change (#1335).
