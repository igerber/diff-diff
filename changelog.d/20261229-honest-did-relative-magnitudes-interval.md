### Behavioral Changes
- **`HonestDiD(method="relative_magnitude")` reports the conditional least-favorable hybrid interval of
  Rambachan & Roth (2023)**, the default of the R `HonestDiD` package for this restriction. The
  previous interval widened the identified set by a normal margin and treated the estimated largest
  pre-treatment change as known, so a nominal 95% interval could cover the true effect in under 70%
  of samples. The new interval allows for the sampling error in that change. `ci_lb`, `ci_ub`,
  significance, breakdown values, `power_by_M` and the reports that quote them change for `M > 0`;
  intervals are wider in most cases. The identified set, `M = 0`, `method="smoothness"` and
  `method="combined"` are unchanged. `ci_method` is now `"C-LF"` for this restriction.
