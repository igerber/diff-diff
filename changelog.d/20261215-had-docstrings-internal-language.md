### Documentation
- **`HeterogeneousAdoptionDiD` docstrings describe current behaviour**: the
  docstrings of `had`, `had_pretests` and `local_linear` (the estimator,
  its results classes, the pretests and the local-linear helpers) no longer
  cite internal milestone names, ledger ids, PR numbers, tracking files,
  test-infrastructure pointers, internal tutorial ids or promises of future work. Limitations are
  stated as such (repeated cross-sections, replicate-weight pretests, QUG
  under a survey design, `vce` modes other than `"nn"`). Two error messages
  in `local_linear` drop the same test-infrastructure wording.
- **HAD survey limitations documented**: `HeterogeneousAdoptionDiD.fit()`
  states that on the staggered event-study path the survey design is
  resolved on the retained sample, so when whole PSUs or strata are dropped
  the design counts, `df_survey`, FPC fractions and SEs can differ from
  full-design values; `stute_test`, `stute_joint_pretest`,
  `joint_pretrends_test` and `did_had_pretest_workflow` state that a census
  design with positive `df_survey` (`fpc` equal to the sampled PSU count in
  every stratum) gives uncalibrated Stute p-values.
- **`BandwidthResult.b_mse` described correctly**: it is the selector's
  bias-correction bandwidth, reported for diagnostics;
  `bias_corrected_local_linear` with an automatic bandwidth uses `b = h`.
- **`ChaisemartinDHaultfoeuille.fit()` `unit` docstring corrected**: the
  `ValueError` fires when treatment values differ within a `(unit, time)`
  cell (rows with zero survey weight are excluded first), not for a
  fractional dose; a constant non-binary dose is supported.
- Leftover release narration and dated tags removed from a few other public
  docstrings (`ChaisemartinDHaultfoeuille` heterogeneity notes, `rdd`,
  `rdplot`, `synthetic_control_results`, `twfe_weights_results`, `utils`,
  `pretrends`).

### Testing
- The docstring guard covers the whole package (the HAD-family allowlist is
  removed). It now also reads definitions inside module- and class-level
  control flow and follows Sphinx's attribute-docstring scope, so a string
  after a local or private assignment is no longer flagged. The shared
  pattern table adds compatibility narration ("backcompat") and dated
  milestone tags ("post-2026-05-15:").
