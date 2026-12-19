### Behavioral Changes
- **`DiagnosticReport` / `BusinessReport`: the event-study pre-trend check uses
  Bonferroni on small samples.** The joint Wald test found a violation far too
  often when there was none: 24% to 29% of the time with 6 treated units and
  four pre-periods for `CallawaySantAnna`, `SunAbraham`, `StackedDiD` and
  `TwoStageDiD`, at a nominal 5%. With fewer than 10 treated (or comparison)
  units or clusters per tested pre-period the check now takes the smallest
  per-period p-value with a Bonferroni correction, and the verdict says so. When
  this rule applies and the smallest group has fewer than 12 units, the report
  also warns that false alarms remain likely: about half the time or more when a
  pre-period rests on 1 or 2 units. Larger samples are unchanged. New section keys:
  `n_smallest_group` and `smallest_group_kind`.
- **`HonestDiD(method="smoothness")` warns at `M=0` on small samples.** The
  interval is unchanged, but it excludes zero too often with few units: 11% to
  28% of the time with 5 to 10 treated units and four pre-periods, at a nominal
  5%. `fit`, `sensitivity_analysis` and `breakdown_value` now warn below 10
  treated (or comparison) units or clusters per pre-period.
